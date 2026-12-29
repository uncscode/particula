"""Build edition-local source links and printable third-party notices."""

import csv
import re
from pathlib import Path

from lxml import html

HERE = Path(__file__).parent
TITLE = "Sources and permissions"
LICENSES = {
    "CC BY 4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC BY 3.0": "https://creativecommons.org/licenses/by/3.0/",
    "CC0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC BY-NC 2.0": "https://creativecommons.org/licenses/by-nc/2.0/",
}
# Keep the object carrying the license distinct from its related record.
RELATED = {
    "ewing": (
        "Copy used for the readings",
        "https://escholarship.org/uc/item/8874s71j",
        "Publisher’s article",
    ),
    "oceano": (
        "Dryad dataset",
        "https://doi.org/10.5061/dryad.rn8pk0p5n",
        "Zenodo copy",
    ),
}
FONTS = ("Liberation-2.1.5", "DejaVu-2.37")
CAPTIONS = {
    "mignani": "Mignani",
    "engelbrecht": "Engelbrecht",
    "fan": "Fan et al.",
}
DETAILS = {
    "mignani": (
        "Claudia Mignani, Jessie M. Creamean, Lukas Zimmermann, Christine "
        "Alewell and Franz Conen (2019). New type of evidence for secondary "
        "ice formation at around −15 °C in mixed-phase clouds. Particula "
        "contributors estimated counts from the bars in Fig. 2 and redrew "
        "the chart."
    ),
    "engelbrecht": (
        "Johann P. Engelbrecht, Georgiy Stenchikov, P. Jish Prakash, Traci "
        "Lersch, Anatolii Anisimov and Illia Shevchenko (2017). Physical and "
        "chemical properties of deposited airborne particulates over the "
        "Arabian Red Sea coastal plain. For the right panel, Particula "
        "contributors converted monthly deposits in Table 4 to daily means "
        "and plotted them against monthly means calculated from AERONET "
        "Version 3, Level 2.0 optical depths. We thank Yoshihide Wada, "
        "the investigator named in the data file, and the KAUST Campus "
        "AERONET team for maintaining the site and providing the data."
    ),
    "fan": (
        "Siteng Fan, Daniel Zhao, Cheng Li, Donald E. Shemansky, Mao-Chang "
        "Liang and Yuk L. Yung (2022). Chemical species in Titan’s upper "
        "atmosphere observed by Cassini/UVIS stellar occultations. "
        "doi:10.5281/zenodo.6466566. Using T41i_LOS.csv and T41i_Den.csv, "
        "Particula contributors converted logarithms to columns, calculated "
        "the gas ratio and drew the profiles."
    ),
    "ewing": (
        "H. A. Ewing, K. C. Weathers, P. H. Templer, T. E. Dawson, "
        "M. K. Firestone, A. M. Elliott and V. K. S. Boukili (2009). "
        "Fog water and ecosystem function: heterogeneity in a California "
        "redwood forest. Particula contributors read 44 plotted values "
        "from each panel, Fig. 2A (rain) and 2B (fog), grouped them into "
        "six distance bands and calculated means and standard errors. "
        "Noncommercial terms apply to the source article. Check permissions "
        "before commercial reuse."
    ),
    "modis": (
        "NASA Terra MODIS detector tables. Particula contributors normalized "
        "each response by area, averaged 40 detectors per band and scaled "
        "each peak to one."
    ),
    "xu": (
        "W. Xu, Y. J. Yoon and D. Ceburnis (2026). Aerosol measurement KSJ "
        "station. Particula contributors matched HTDMA, SMPS and CCN records "
        "for 373 hours and calculated predictions and averages. See the "
        "companion article cited with the dataset."
    ),
}


def records(ids):
    """Select by source route, independently of section or spine numbering."""
    with (HERE / "sources.csv").open() as stream:
        return [
            (ids[route], anchor, label, url)
            for route, anchor, label, url in list(csv.reader(stream))[1:]
            if route in ids
        ]


def notices():
    """Preserve the text of the upstream font notices."""
    for font in FONTS:
        yield font, (HERE / f"{font}-LICENSE.txt").read_text().strip()


def add_link(parent, href, text):
    """Append a visible link without interpreting the label as markup."""
    link = html.Element("a", href=href)
    link.text = text
    parent.append(link)


def add_credits(nav, ids, articles):
    """Append back matter after selecting the standalone or combined routes."""
    page = html.fromstring(f"<div><h1>{TITLE}</h1></div>")
    intro = html.Element("p")
    intro.text = (
        "The project MIT license does not grant rights to third-party "
        "material. Follow each credit to the caption or reference for "
        "authors, methods and source notes. License labels describe the "
        "cited sources. Check individual objects and any exclusions before "
        "reuse."
    )
    page.append(intro)
    rows = records(ids)
    for label, terms in LICENSES.items():
        if any(row[2] == label for row in rows):
            p = html.Element("p")
            p.text = label + " · "
            add_link(p, terms, terms)
            page.append(p)

    for n, row in enumerate(rows, 1):
        page.append(source_entry(articles, row, n))

    for key, root in articles.items():
        for p in root.iter("p"):
            if re.search(
                r"\b(?:CC BY|CC0)\b", p.text_content()
            ) and not p.xpath("./a[starts-with(@href,'credits.xhtml#')]"):
                raise ValueError(f"Unregistered license in {key}")

    for font, notice in notices():
        heading = html.Element("h2")
        heading.text = f"Font notices · {font}"
        page.append(heading)
        for paragraph in notice.split("\n\n"):
            p = html.Element("p")
            p.text = paragraph
            page.append(p)
    nav["items"].append({"slug": "credits", "label": TITLE})
    ids["credits"] = "credits"
    articles["credits"] = page


def source_targets(root, anchor, label, url):
    """Match reference IDs and find renumbered captions by attribution."""
    if anchor == "modis":
        (ref,) = root.xpath(
            ".//p[.//a[@href=$url and text()='NASA detector tables']]",
            url=url,
        )
    else:
        (ref,) = root.xpath(".//p[a[@id=$anchor]]", anchor=anchor)
    if not ref.xpath(".//a[@href=$url]", url=url):
        raise ValueError(f"Missing source {url}")
    if anchor in RELATED:
        _, related, _ = RELATED[anchor]
        if not ref.xpath(".//a[@href=$url]", url=related):
            raise ValueError(f"Missing related record {related}")
        source = ref.find(f".//a[@href='{url}']")
        if label not in (source.tail or ""):
            raise ValueError(f"Misplaced license for {anchor}")
    targets = [ref]
    if anchor in CAPTIONS:
        (caption,) = [
            p
            for p in root.iter("p")
            if p.text_content().strip().startswith("Figure ")
            and CAPTIONS[anchor] in p.text_content()
            and label in p.text_content()
        ]
        targets.append(caption)
    return targets


def source_entry(articles, row, n):
    """Link the entry and its article paragraphs in both directions."""
    key, anchor, label, url = row
    root = articles[key]
    targets = source_targets(root, anchor, label, url)
    entry = html.Element("p", id=anchor)
    entry.text = f"Credit {n} · "
    for i, target in enumerate(targets):
        text = target.text_content().strip()
        if (label and anchor != "mignani") or i:
            if re.findall(r"CC BY(?:-[A-Z-]+)?(?: [0-9.]+\d)?|CC0", text) != [
                label
            ]:
                raise ValueError(f"License drift for {anchor}")
        dest = f"credit-{anchor}-{i}"
        if target.get("id"):
            raise ValueError(f"Existing paragraph target for {anchor}")
        target.set("id", dest)
        number = text.split()[0] if not i else text.split()[1]
        locator = (
            "Detector curves"
            if not label
            else (f"Figure {number}" if i else f"Reference {number}")
        )
        add_link(entry, f"{key}.xhtml#{dest}", locator)
        entry[-1].tail = " · "
        # A wrapped marker can yield several annotations. Give each
        # paragraph a unique destination so every relation is verifiable.
        if i:
            entry[-1].set("id", anchor + "-caption")
        target_id = anchor + "-caption" if i else anchor
        add_link(target, f"credits.xhtml#{target_id}", f" [Credit {n}]")
    entry[-1].tail += root[0].text_content().strip() + ". "
    if anchor in DETAILS:
        entry[-1].tail += DETAILS[anchor] + " "
    if anchor in RELATED:
        other, related, licensed = RELATED[anchor]
        entry[-1].tail += other + " · "
        add_link(entry, related, related)
        entry[-1].tail = ". " + licensed + " · "
    add_link(entry, url, url)
    if label:
        entry[-1].tail = " · " + label

    return entry
