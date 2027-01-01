"""Resolve handbook citations without using page order as identity."""

import csv
import re
from collections import Counter
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path

from markdown_it import MarkdownIt

HERE = Path(__file__).resolve().parent
DOCS = HERE.parents[1] / "docs"
PARTS = ("I", "II", "III", "IV", "V", "VI", "VII")
# Section counts in chapter order, grouped by part.
LAYOUTS = {
    "december": (
        (5, 5, 6, 4, 5, 7, 5, 5, 7),
        (8, 8, 4, 3, 7, 5),
        (4, 4, 5, 5, 4, 4),
        (4, 5, 4, 5),
        (4, 4, 4, 5),
    ),
    "january": (
        (5, 5, 6, 4, 5, 2),
        (5, 5, 5, 8),
        (8, 8, 4),
        (3, 7, 5),
        (4, 4, 5, 5, 4, 4),
        (4, 5, 4, 5),
        (4, 4, 4, 5),
    ),
}


@dataclass(frozen=True)
class Section:
    """One permanent destination with an optional historical label."""

    key: str
    chapter_key_december: str
    december: str
    january: str
    title: str
    route: str


@dataclass(frozen=True)
class Entry:
    """One source index occurrence, before editorial grouping."""

    preferred_term: str
    aliases: str
    part: str
    permanent_key: str
    anchor: str
    entry_type: str
    related_terms: str


def split_terms(value: str) -> tuple[str, ...]:
    """Split a raw aliases or related_terms cell without changing spelling."""
    return tuple(
        term.strip() for term in re.split(r"[;|]", value) if term.strip()
    )


def term_metadata(rows):
    """Collect aliases and related terms before filtering rows by volume."""
    groups = {}
    for row in rows:
        group = groups.setdefault(
            row["preferred_term"], {"aliases": {}, "related_terms": {}}
        )
        for field, terms in group.items():
            terms.update(dict.fromkeys(split_terms(row[field])))
    return {
        name: {field: tuple(terms) for field, terms in group.items()}
        for name, group in groups.items()
    }


def display_type(entry_type: str) -> str:
    """Normalize the source category for a consistent printed label."""
    label = entry_type.strip().casefold()
    return "worked example" if label == "example" else label


_MARKDOWN_H1 = "data-handbook-markdown-h1"


class _ArticleParser(HTMLParser):
    """Read active headings and IDs from rendered article markup."""

    # Python 3.12 only enables raw text for script and style by default.
    # Match the website's scripting-enabled HTML fragment parser. Older
    # patch releases also lack a separate escapable text mode.
    CDATA_CONTENT_ELEMENTS = (
        "script",
        "style",
        "xmp",
        "iframe",
        "noembed",
        "noframes",
        "noscript",
    )
    if not hasattr(HTMLParser, "RCDATA_CONTENT_ELEMENTS"):
        CDATA_CONTENT_ELEMENTS += ("textarea", "title")

    text_elements = frozenset(CDATA_CONTENT_ELEMENTS) | {"textarea", "title"}

    def __init__(self):
        super().__init__()
        self.in_html_block = False
        self.ids = Counter()
        self.template_depth = 0
        self.headings = []
        self.heading = None

    def handle_starttag(self, tag, attrs):
        if tag == "plaintext":
            raise ValueError("Unsupported plaintext element")
        if tag in self.text_elements and not self.in_html_block:
            raise ValueError(f"Keep <{tag}> in a standalone raw HTML block")
        if not self.template_depth:
            self.ids.update(value for name, value in attrs if name == "id")
            if tag == "h1":
                if _MARKDOWN_H1 not in dict(attrs):
                    raise ValueError("Expected Markdown H1, found raw HTML")
                self.heading = []
        if tag == "template":
            self.template_depth += 1

    def handle_startendtag(self, tag, attrs):
        if tag == "template":
            raise ValueError("Self-closing template is unsupported")
        if tag in self.text_elements:
            raise ValueError(f"Self-closing text element is unsupported: {tag}")
        super().handle_startendtag(tag, attrs)

    def handle_data(self, data):
        if not self.template_depth and self.heading is not None:
            self.heading.append(data)

    def handle_endtag(self, tag):
        if tag == "template" and self.template_depth:
            self.template_depth -= 1
        elif (
            tag == "h1" and not self.template_depth and self.heading is not None
        ):
            self.headings.append("".join(self.heading))
            self.heading = None


@lru_cache(maxsize=160)
def _page_metadata(source):
    # Cache by content so a changed article is always checked afresh.
    if source.startswith("---\n"):
        source = source.split("\n---\n", 1)[-1]
    # Mark only Markdown headings so the active H1 must itself be Markdown.
    if _MARKDOWN_H1 in source.lower():
        raise ValueError("Reserved Markdown H1 marker in source")
    markdown = MarkdownIt("commonmark")
    tokens = markdown.parse(source)
    parser = _ArticleParser()
    start = 0
    for end, token in enumerate(tokens, 1):
        if token.type == "heading_open" and token.tag == "h1":
            token.attrSet(_MARKDOWN_H1, "1")
        # Astro can expose markup in inline or split text elements.
        # Only a complete raw HTML block may contain a text element.
        if token.type in ("html_block", "inline"):
            parser.in_html_block = token.type == "html_block"
            parser.feed(
                markdown.renderer.render(
                    tokens[start:end], markdown.options, {}
                )
            )
            if parser.cdata_elem:
                raise ValueError(
                    f"Keep <{parser.cdata_elem}> within one Markdown block"
                )
            start = end
    parser.in_html_block = False
    parser.feed(markdown.renderer.render(tokens[start:], markdown.options, {}))
    parser.close()
    if parser.template_depth:
        raise ValueError("Unclosed template")
    return parser.headings, parser.ids


def _read(path, record):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != [field.name for field in fields(record)]:
            raise ValueError(f"Unexpected columns in {path}")
        rows = []
        for row in reader:
            if len(row) != len(fields(record)):
                raise ValueError(f"Invalid row at {path}:{reader.line_num}")
            rows.append(record(*row))
        return tuple(rows)


def _labels(layout):
    return [
        f"{PARTS[p]}.{chapter}.{section}"
        for p, counts in enumerate(layout)
        for chapter, count in enumerate(counts, 1)
        for section in range(1, count + 1)
    ]


class Concordance:
    """Validate the two edition maps against explicit Markdown anchors."""

    def __init__(self, sections, entries, docs=DOCS):
        """Check identities, edition layouts and passage targets."""
        self.sections = tuple(sections)
        self.entries = tuple(entries)
        self._maps = {name: {} for name in ("key", "route", *LAYOUTS)}
        self._anchors = {}
        self._validate_sections(docs)
        self._validate_entries()

    def _register_section(self, section):
        for name, mapping in self._maps.items():
            value = getattr(section, name)
            if name == "december" and section.key == "9.8":
                if value or section.chapter_key_december:
                    raise ValueError("Unexpected December history for 9.8")
                continue
            if not value or value in mapping:
                raise ValueError(f"Empty or duplicate {name}: {value}")
            mapping[value] = section

    def _validate_sections(self, docs):
        chapters = {}
        for section in self.sections:
            self._register_section(section)
            self._validate_article(section, docs)
            if not section.december:
                continue
            chapter = section.december.rsplit(".", 1)[0]
            code = section.chapter_key_december
            if not code or chapters.setdefault(chapter, code) != code:
                raise ValueError(f"Inconsistent chapter key for {chapter}")
        if len(set(chapters.values())) != len(chapters):
            raise ValueError("Reused December chapter key")
        for edition, layout in LAYOUTS.items():
            if set(self._maps[edition]) != set(_labels(layout)):
                raise ValueError(f"Incomplete or invalid {edition} numbering")
        if list(self._maps["january"]) != _labels(LAYOUTS["january"]):
            raise ValueError("Expected January reading order")

    def _validate_article(self, section, docs):
        if not section.title or not re.fullmatch(
            r"theory/(?:[a-z0-9-]+/)*[a-z0-9-]+", section.route
        ):
            raise ValueError(f"Invalid title or route for {section.key}")
        source = docs / f"{section.route}.md"
        headings, self._anchors[section.key] = _page_metadata(
            source.read_text(encoding="utf-8")
        )
        self.url("key", section.key)
        if headings != [f"{section.key} {section.title}"]:
            raise ValueError(f"H1 mismatch for {section.route}: {headings}")

    def _validate_entries(self):
        seen = set()
        for entry in self.entries:
            section = self.lookup("key", entry.permanent_key)
            identity = (entry.preferred_term, section.key, entry.anchor)
            if identity in seen:
                raise ValueError(f"Duplicate index target {identity}")
            seen.add(identity)
            if (
                not entry.preferred_term.strip()
                or not entry.entry_type.strip()
                or entry.part != section.december.split(".")[0]
            ):
                raise ValueError(f"Invalid index metadata for {identity}")
            self.url("key", section.key, entry.anchor)
        historical = sum(bool(entry.part) for entry in self.entries)
        if historical != 587:
            raise ValueError(
                f"Expected 587 historical rows, found {historical}"
            )
        if len(seen) != 595:
            raise ValueError(f"Expected 595 index entries, found {len(seen)}")

    def lookup(self, namespace, value):
        """Resolve an exact key, route or edition-qualified number."""
        try:
            return self._maps[namespace][value]
        except KeyError as exc:
            raise ValueError(f"Unknown {namespace}: {value}") from exc

    def url(self, namespace, value, anchor=None):
        """Return a canonical section or page-local passage URL."""
        section = self.lookup(namespace, value)
        if anchor is None:
            anchor = f"theory-{section.key}"
        if self._anchors[section.key][anchor] != 1:
            raise ValueError(f"Missing or ambiguous {section.route}#{anchor}")
        return f"https://particula.science/{section.route}/#{anchor}"

    def index_rows(self, edition):
        """Join raw occurrences to both editions and select a part."""
        if edition not in LAYOUTS:
            raise ValueError(f"Unknown edition: {edition}")
        for entry in self.entries:
            section = self.lookup("key", entry.permanent_key)
            number = getattr(section, edition)
            if not number:
                continue
            yield {
                **asdict(entry),
                "december": section.december,
                "january": section.january,
                "january_part": section.january.split(".")[0],
                "url": self.url("key", section.key, entry.anchor),
                "selected_number": number,
                "selected_part": number.split(".")[0],
            }

    def volume_index(self, edition, part):
        """Group local locations with edition-wide terms and target parts."""
        rows = list(self.index_rows(edition))
        metadata = term_metadata(rows)
        parts = {}
        locations = {}
        for row in rows:
            name = row["preferred_term"]
            parts.setdefault(name, {})[row["selected_part"]] = None
            if row["selected_part"] == part:
                locations.setdefault(name, []).append(row)
        if not locations:
            raise ValueError(f"Unknown or empty {edition} part: {part}")
        return {
            name: {
                "locations": local,
                "aliases": metadata[name]["aliases"],
                "see_also": {
                    target: tuple(parts[target])
                    for target in metadata[name]["related_terms"]
                },
            }
            for name, local in locations.items()
        }


def load():
    """Read the tracked registry relative to this module."""
    return Concordance(
        _read(HERE / "sections.csv", Section),
        _read(HERE / "index.csv", Entry),
    )


if __name__ == "__main__":
    book = load()
    print(
        f"Validated {len(book.sections)} sections, {len(book.entries)} entries"
    )
