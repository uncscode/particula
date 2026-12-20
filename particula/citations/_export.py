"""Offline presentation of selected, frozen citation records."""

import json
import os
import re
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory

from particula.citations._records import Record

_FIELDS = {
    "container-title": "journal",
    "volume": "volume",
    "issue": "number",
    "page": "pages",
    "publisher": "publisher",
    "publisher-place": "address",
    "edition": "edition",
    "DOI": "doi",
    "ISBN": "isbn",
    "URL": "url",
    "note": "note",
}
_TYPES = {"article-journal": "article", "book": "book"}
_SPECIAL = {c: "\\" + c for c in "&%$#_{}"}
_SPECIAL.update(
    {
        "{": r"\textbraceleft{}",
        "}": r"\textbraceright{}",
        "\\": r"\textbackslash{}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
)
_ACCENTS = dict(
    zip("\u0300\u0301\u0302\u0303\u0308\u030a\u0327", "`'^~\"rc", strict=True)
)


def _tex(text: str) -> str:
    if "--" in text:
        raise ValueError("Unsupported classic BibTeX literal dash sequence")
    if any(c in text for c in "|<>{}"):
        raise ValueError(
            "Unsupported classic BibTeX text containing |, <, > or braces"
        )
    parts = []
    for c in unicodedata.normalize("NFC", text):
        decomp = unicodedata.normalize("NFD", c)
        if c in _SPECIAL:
            parts.append(_SPECIAL[c])
        elif " " <= c <= "~":
            parts.append(c)
        elif len(decomp) == 2 and decomp[0].isascii() and decomp[1] in _ACCENTS:
            parts.append("{\\" + _ACCENTS[decomp[1]] + "{" + decomp[0] + "}}")
        else:
            raise ValueError(
                f"Unsupported classic BibTeX character U+{ord(c):04X}"
            )
    return "".join(parts)


def _single_group(text: str) -> bool:
    """Recognize one outer group in the balanced output of the TeX encoder."""
    if not text.startswith("{"):
        return False
    depth = 0
    for i, char in enumerate(text):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return i == len(text) - 1
    return False


def _name(name: Record, *, bib: bool = False) -> str:
    if "literal" in name:
        return "{" + _tex(name["literal"]) + "}" if bib else name["literal"]
    fields = {}
    for field, value in name.items():
        if bib and ("," in value or re.search(r"\band\b", value, re.I)):
            raise ValueError(
                "Unsupported BibTeX name separator inside personal name"
            )
        fields[field] = _tex(value) if bib else value
    if bib and any(c.isspace() for c in name["family"]):
        fields["family"] = "{" + fields["family"] + "}"
    family = fields["family"]
    if particle := fields.get("non-dropping-particle"):
        separator = "" if particle.endswith(("'", "’", "-")) else " "
        family = particle + separator + family
    if bib:
        # Classic name styles treat an unprotected hyphen as a separator.
        family = family.replace("-", "{-}")
        given = fields.get("given", "{}")
        if "suffix" in fields:
            return f"{family}, {fields['suffix']}, {given}"
        if (
            "given" not in fields
            and not _single_group(family)
            and not any(c.isspace() for c in family)
        ):
            return family
        return f"{family}, {given}"
    return ", ".join(
        [family] + [fields[k] for k in ("given", "suffix") if k in fields]
    )


def _field(key: str, value: str) -> str:
    if key in {"DOI", "URL"}:
        if not re.fullmatch(r"[!-~]+", value) or any(
            c in value for c in "{}\\"
        ):
            raise ValueError(f"Unsupported literal BibTeX {key}: {value}")
        return value
    if key == "page":
        parts = re.split(r"(?<=\d)(?:--|–|-)(?=\d)", value)
        return "--".join(_tex(part) for part in parts)
    return _tex(value)


def _bib(work: Record) -> tuple[str, list[str]]:
    kind = _TYPES.get(work["type"], "misc")
    warnings = []
    if any("non-dropping-particle" in n for n in work["author"]):
        warnings.append(
            "name particle retained without CSL dropping distinction"
        )
    authors = [_name(n, bib=True) for n in work["author"]]
    if any(name.endswith(", {}") for name in authors):
        warnings.append(
            "styles that abbreviate given names (including abbrv) may print "
            "a stray period for an empty given name. Plain may add a space."
        )
    if kind == "misc":
        warnings.append(f"{work['type']} exported as generic @misc")
    fields = {
        "author": " and ".join(authors),
        "title": "{" + _tex(work["title"]) + "}",
    }
    if "issued" in work:
        date = work["issued"]["date-parts"][0]
        fields["year"] = str(date[0])
        if len(date) > 1:
            warnings.append("issued reduced to year")
    for key, target in _FIELDS.items():
        if key in work:
            fields[target] = _field(key, work[key])
    for key in ("source", "version"):
        if key in work:
            warnings.append(f"{key} omitted")
    lines = [f"@{kind}{{{work['id']},"] + [
        f"  {k} = {{{v}}}," for k, v in fields.items()
    ]
    return "\n".join([*lines, "}"]), [f"{work['id']}: {w}" for w in warnings]


def explain(data: Record, key: str) -> str:
    """Show every recorded association, including its original priority."""
    group = data["works"][key]
    work = group["work"]
    lines = [
        f"{key} [{group['priority']}] {work['title']}",
        "Authors: " + "; ".join(_name(n) for n in work["author"]),
    ]
    for field, value in sorted(work.items()):
        if field in {"id", "title", "author"}:
            continue
        if field == "issued":
            value = "-".join(map(str, value["date-parts"][0]))
        lines.append(f"{field}: {value}")
    for use in group["uses"]:
        lines.append(
            "Use: "
            + ", ".join(
                f"{k}={', '.join(v) if isinstance(v, list) else v}"
                for k, v in sorted(use.items())
            )
        )
    return "\n".join(lines)


def render(data: Record, *, markdown: bool = False) -> str:
    """Group selected references and disclose coverage for each execution."""

    def heading(s: str) -> str:
        return "## " + s if markdown else s

    def block(s: str) -> str:
        return (
            "\n".join("    " + line for line in s.splitlines())
            if markdown
            else s
        )

    preview = data.get("kind") == "configuration"
    lines = [heading("Configuration preview" if preview else "Selected runs")]
    if preview:
        lines.append(
            "Candidate references derived from the native CPU configuration."
        )
        for row in data["components"]:
            status = row.get("gap", row.get("scope"))
            lines.append(
                block(
                    f"{row['path']}: {row['component']} "
                    f"({row['basis']}, {status})"
                )
            )
        lines.extend(
            block("Unresolved: " + json.dumps(row, sort_keys=True))
            for row in data["unresolved"]
        )
    for run, digest in sorted(data.get("runs", {}).items()):
        snap = data["snapshots"][digest]
        details = [
            f"{data['labels'][run]} ({run})" if run in data["labels"] else run,
            f"Coverage: {snap['coverage']} through {snap['boundary']}",
        ]
        details.extend(
            f"Inherited source execution (including transitive sources): {key}"
            for key in snap.get("inherited_from", ())
        )
        details.extend(f"Gap: {gap}" for gap in snap["gaps"])
        details.extend(
            "Unresolved: " + json.dumps(row, ensure_ascii=False, sort_keys=True)
            for row in data["unresolved"][run]
        )
        lines.append(block("\n".join(details)))
    for priority in ("P1", "P2", "P3"):
        lines.append(heading(priority))
        entries = [
            block(explain(data, k))
            for k, g in sorted(data["works"].items())
            if g["priority"] == priority
        ]
        lines.extend(entries or ["No selected references."])
    return "\n\n".join(lines) + "\n"


def export(data: Record, path: Path, format: str) -> tuple[str, ...]:
    """Write UTF-8 output and return per-work conversion losses."""
    warnings: list[str] = []
    works = [g["work"] for _, g in sorted(data["works"].items())]
    if format in ("text", "markdown"):
        result = render(data, markdown=format == "markdown")
    elif format == "csl-json":
        result = (
            json.dumps(works, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n"
        )
    elif format == "bibtex":
        keys = [w["id"].casefold() for w in works]
        if len(set(keys)) != len(keys):
            raise ValueError("Ambiguous case-insensitive BibTeX keys")
        entries = []
        for work in works:
            entry, losses = _bib(work)
            entries.append(entry)
            warnings.extend(losses)
        result = "\n".join("% " + w.replace("@misc", "misc") for w in warnings)
        result = "\n\n".join(filter(None, [result, *entries])) + "\n"
    else:
        raise ValueError(f"Unknown citation export format: {format}")
    outputs = []
    if data.get("kind") == "configuration" and format in ("bibtex", "csl-json"):
        companion = path.with_name(path.name + ".provenance.json")
        if format == "bibtex":
            result = "% Configuration-derived candidate bibliography\n" + result
        outputs.append(
            (
                companion,
                json.dumps(data, sort_keys=True, ensure_ascii=False) + "\n",
            )
        )
    outputs.append((path, result))
    _publish(outputs)
    return tuple(warnings)


def _publish(outputs: list[tuple[Path, str]]) -> None:
    """Keep inode witnesses for every destination until all links succeed."""
    with TemporaryDirectory(
        dir=outputs[0][0].parent, prefix=".particula-export-"
    ) as tmp:
        links = []
        for i, (destination, content) in enumerate(outputs):
            staged = Path(tmp) / str(i)
            staged.write_bytes(content.encode("utf-8"))
            links.append((staged, destination))
        try:
            for staged, destination in links:
                os.link(staged, destination)
        except BaseException:
            # A signal can arrive after link(2) succeeds but before os.link
            # returns. Inspect the actual links, including the interrupted one.
            for staged, destination in reversed(links):
                try:
                    if os.path.samestat(staged.stat(), destination.lstat()):
                        destination.unlink()
                except FileNotFoundError:
                    pass
            raise
