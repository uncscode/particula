"""Generate the seven local indexes from the edition-wide concordance."""

import argparse
import json
import re
from collections import defaultdict
from unicodedata import normalize

from concordance import DOCS, PARTS, display_type, load

# Routes follow subjects, even when the part numbers change.
DIRECTORIES = dict(
    zip(
        PARTS,
        (
            "part-i",
            "weather-climate",
            "part-ii",
            "observations-remote-sensing",
            "part-iii",
            "part-iv",
            "part-v",
        ),
        strict=True,
    )
)
LEGACY_IDS = {
    "Kappa, hygroscopicity parameter (dimensionless)": "kappa-hygroscopicity",
    "Kappa, particle diffusivity (m² s⁻¹)": "kappa-particle-diffusivity",
    "PM₂.₅": "pm-",
    "CO₂ tracer": "carbon-dioxide-tracer-subscript",
}


def fragment(part, term):
    """Keep published term fragments stable, including subscript aliases."""
    ascii_term = normalize("NFKD", term).encode("ascii", "ignore").decode()
    slug = re.sub("[^a-z0-9]+", "-", ascii_term.lower()).strip("-")
    return ("entry-" if part == "VI" else "") + LEGACY_IDS.get(term, slug)


def reference(part, target, term):
    """Qualify a reference only when readers need to change volumes."""
    anchor = fragment(target, term)
    if target == part:
        return f"[{term}](#{anchor})"
    path = f"../{DIRECTORIES[target]}/subject-index.md"
    return f"[{term} in Part {target}]({path}#{anchor})"


def names(terms):
    """Include alternate spellings in the alphabetical lookup."""
    return set(terms).union(*(term["aliases"] for term in terms.values()))


def moved_names(book, part):
    """Map old bookmarks to destinations of passages from that same part."""
    old = {"I": "I", "III": "II"}.get(part)
    if not old:
        return {}
    moved = {}
    for term, data in book.volume_index("december", old).items():
        targets = {row["january_part"] for row in data["locations"]} - {part}
        if targets:
            for name in (term, *data["aliases"]):
                moved[name] = sorted(targets)
    return moved


def entries(book, part):
    """Yield local locations, aliases and redirects for older bookmarks."""
    terms = book.volume_index("january", part)
    moved = moved_names(book, part)
    for term, data in terms.items():
        fields = [f"**{term}**"]
        for row in data["locations"]:
            section = book.lookup("key", row["permanent_key"])
            path = section.route.removeprefix("theory/")
            label = display_type(row["entry_type"])
            fields.append(
                f"{label} [{section.january}](../../{path}.md#{row['anchor']})"
            )
        # Keep the local passages and point to the rest of this same entry.
        for target in moved.get(term, ()):
            fields.append(reference(part, target, term))
        related = []
        for name, targets in data["see_also"].items():
            for target in (part,) if part in targets else targets:
                related.append(reference(part, target, name))
        if related:
            fields.append("see also " + ", ".join(related))
        yield term, " · ".join(fields)
        for alias in data["aliases"]:
            yield alias, f"{alias} · see {reference(part, part, term)}"

    # A completely relocated term or alias only needs an onward link.
    for name in moved.keys() - names(terms):
        yield (
            name,
            " · ".join(reference(part, target, name) for target in moved[name]),
        )


def render(book, part):
    """Build a reproducible index body, retaining the editorial opening."""
    groups = defaultdict(list)
    anchors = set()
    for name, text in sorted(
        entries(book, part), key=lambda item: item[0].casefold()
    ):
        anchor = fragment(part, name)
        if not anchor or anchor in anchors:
            raise ValueError(
                f"Duplicate or empty index fragment in {part}: {anchor}"
            )
        anchors.add(anchor)
        legacy = (
            '<a id="kappa"></a>' if anchor == "kappa-hygroscopicity" else ""
        )
        groups[name[0].upper()].append(f'- {legacy}<a id="{anchor}"></a>{text}')
    blocks = [" · ".join(f"[{key}](#{key.lower()})" for key in groups)]
    for key, rows in groups.items():
        blocks.extend([f"## {key}", "\n".join(rows)])
    return "\n\n".join(blocks)


def index_path(part):
    """Locate the tracked Markdown index for a subject."""
    return DOCS / "theory/parts" / DIRECTORIES[part] / "subject-index.md"


def updated_index(book, part):
    """Replace only the alphabetical body between its navigation links."""
    original = index_path(part).read_text()
    start = original.index("[A](#a)")
    end = original.index("[Handbook subject index]")
    return original[:start] + render(book, part) + "\n\n" + original[end:]


def rendered_targets(book):
    """Describe the public routes, titles and links expected after Astro."""
    articles = {
        section.route: {
            "title": f"{section.january} {section.title}",
            "ids": [f"theory-{section.key}"],
        }
        for section in book.sections
    }
    for section, following in zip(
        book.sections, book.sections[1:], strict=False
    ):
        if section.january.split(".")[0] != following.january.split(".")[0]:
            articles[section.route]["next"] = following.route
    for row in book.entries:
        ids = articles[book.lookup("key", row.permanent_key).route]["ids"]
        if row.anchor not in ids:
            ids.append(row.anchor)
    indexes = {}
    for part, directory in DIRECTORIES.items():
        route = f"theory/parts/{directory}/subject-index"
        links = {}
        for name, text in entries(book, part):
            links[fragment(part, name)] = re.findall(r"\]\(([^)]+)\)", text)
        indexes[route] = links
    return {"articles": articles, "indexes": indexes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--targets",
        action="store_true",
        help="Print the site check inputs instead of writing indexes.",
    )
    registry = load()
    if parser.parse_args().targets:
        print(json.dumps(rendered_targets(registry)))
    else:
        for roman in PARTS:
            index_path(roman).write_text(updated_index(registry, roman))
