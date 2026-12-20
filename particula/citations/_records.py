"""Check the closed catalog record types without optional dependencies."""

import re
from datetime import date
from string import ascii_lowercase, ascii_uppercase
from typing import Any
from urllib.parse import unquote, urlsplit

Record = dict[str, Any]
SCHEMA_VERSION = 1
_NONSPACE_CHARS = r"[^\s\x00-\x1f\x7f-\x9f]+"
_DOI = re.compile(r"10\.[0-9]{4,9}/" + _NONSPACE_CHARS)
_DOI_CASE = str.maketrans(ascii_uppercase, ascii_lowercase)
_URL = re.compile(r"https?://(?:%[0-9A-Fa-f]{2}|[^%\\\s\x00-\x1f\x7f-\x9f])+")
_DNS_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
WORK_TYPES = ("article-journal", "book", "software", "dataset", "document")
CATEGORIES = (
    "Software",
    "Process",
    "Implementation",
    "Theory",
    "Definition",
    "Parameterization",
    "Validation",
    "Dataset",
)
PARENT_KINDS = {
    "project": (),
    "section": ("project",),
    "family": ("project",),
    "method": ("section", "family"),
    "implementation": ("method",),
}


def _text(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected nonempty text, got {value!r}")
    value.encode("utf-8")  # Reject unpaired surrogates in JSON escapes.
    return value


def _identifier(value: object) -> str:
    value = _text(value)
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9._-]*", value):
        raise ValueError(f"Invalid identifier: {value!r}")
    return value


def _record(
    value: object, required: str, optional: str = "", *, nested: str = ""
) -> Record:
    """Require exact field sets and check all scalar fields as text."""
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object, got {value!r}")
    missing = set(required.split()) - value.keys()
    extra = value.keys() - (required + " " + optional).split()
    if missing or extra:
        raise ValueError(f"Missing fields {missing}, unexpected fields {extra}")
    for key in value.keys() - nested.split():
        field = _text(value[key])
        if key in {"id", "scope", "work"}:
            _identifier(field)
        if key == "DOI" and not _DOI.fullmatch(field):
            raise ValueError(f"Invalid bare DOI: {field!r}")
    return value


def _array(value: object, *, empty: bool = False) -> list:
    if not isinstance(value, list) or (not empty and not value):
        raise ValueError(f"Expected an array, got {value!r}")
    return value


def _issued(value: object) -> None:
    issued = _record(value, "date-parts", nested="date-parts")
    parts = _array(issued["date-parts"])
    fields = _array(parts[0])
    if (
        len(parts) != 1
        or len(fields) > 3
        or any(type(n) is not int for n in fields)
    ):
        raise ValueError(f"Invalid date-parts: {parts!r}")
    year, month, day = (fields + [1, 1])[:3]
    date(year, month, day)


def isbn_identity(isbn: str) -> str:
    """Validate check digits and map ISBN-10 and ISBN-13 to one prefix."""
    if re.fullmatch(r"[0-9]{9}[0-9X]", isbn):
        digits = [int(c) if c != "X" else 10 for c in isbn]
        if sum((10 - i) * n for i, n in enumerate(digits)) % 11 == 0:
            return "978" + isbn[:9]
    if re.fullmatch(r"97[89][0-9]{10}", isbn):
        if (
            sum((1 if i % 2 == 0 else 3) * int(c) for i, c in enumerate(isbn))
            % 10
            == 0
        ):
            return isbn[:12]
    raise ValueError(f"Invalid ISBN: {isbn!r}")


def doi_key(doi: str) -> str:
    """Fold only ASCII letters for DOI comparison (DOI Handbook §4.3.4)."""
    return doi.translate(_DOI_CASE)


def _host_and_path(url: str) -> tuple[str, str]:
    """Accept HTTP(S) URLs with an ASCII DNS host and optional numeric port."""
    # Check raw input first. urlsplit silently removes some control characters.
    if not _URL.fullmatch(url):
        raise ValueError(f"Invalid URL: {url!r}")
    parsed = urlsplit(url)
    # Check the original authority before .hostname lowercases Unicode.
    # Reading .port also rejects non-numeric and out-of-range ports.
    if (
        not parsed.netloc.isascii()
        or not parsed.hostname
        or parsed.username is not None
        or "[" in parsed.netloc
        or parsed.netloc.endswith(":")
        or parsed.port == 0
    ):
        raise ValueError(f"Invalid URL: {url!r}")
    decoded = unquote(parsed.hostname, encoding="ascii", errors="strict")
    host = decoded.lower().removesuffix(".")
    if len(host) > 253 or not all(
        _DNS_LABEL.fullmatch(label) for label in host.split(".")
    ):
        raise ValueError(f"Invalid DNS host: {url!r}")
    return host, parsed.path


def doi_resolver_path(url: str) -> str | None:
    """Identify a catalog DOI resolver using the validated host."""
    host, path = _host_and_path(url)
    return path if host in {"doi.org", "dx.doi.org", "www.doi.org"} else None


def _url(work: Record) -> None:
    url = work["URL"]
    path = doi_resolver_path(url)
    if path is None:
        return
    # Split before decoding. An encoded slash is DOI data, so /..%2F
    # remains a single segment while /%2e%2e/ could change the target.
    parts = [
        unquote(part, errors="strict")
        for part in path.removeprefix("/").split("/")
    ]
    if any(part in {".", ".."} for part in parts):
        raise ValueError(f"Ambiguous DOI URL path: {url}")
    doi = "/".join(parts)
    if not doi or doi_key(doi) != doi_key(work.get("DOI", "")):
        raise ValueError(f"DOI URL conflicts with DOI: {url}")


def works(value: object) -> list[Record]:
    """Validate a CSL JSON array, preserving field and date precision."""
    records = _array(value)
    for entry in records:
        work = _record(
            entry,
            "id title type author",
            "issued container-title volume issue page publisher "
            "publisher-place edition version DOI ISBN URL source note",
            nested="author issued",
        )
        if work["type"] not in WORK_TYPES:
            raise ValueError(f"Unknown work type: {work['type']}")
        for name in _array(work["author"]):
            if isinstance(name, dict) and "literal" in name:
                _record(name, "literal")
            else:
                _record(name, "family", "given suffix non-dropping-particle")
        if "issued" in work:
            _issued(work["issued"])
        if "URL" in work:
            _url(work)
    return records


def version(value: str) -> tuple[int, ...]:
    """Parse a release bound numerically, rejecting ambiguous versions."""
    if not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", value):
        raise ValueError(f"Invalid version: {value}")
    return tuple(map(int, value.split(".")))


def _scope(entry: object) -> None:
    scope = _record(entry, "id kind parents", "pending", nested="parents")
    if scope["kind"] not in PARENT_KINDS:
        raise ValueError(f"Unknown scope kind: {scope['kind']}")
    parents = _array(scope["parents"], empty=scope["kind"] == "project")
    if scope["kind"] == "project" and parents:
        raise ValueError("The project scope cannot have parents")
    if len({_identifier(p) for p in parents}) != len(parents):
        raise ValueError(f"Duplicate parent of {scope['id']}")


def methods(value: object) -> Record:
    """Check one versioned file before resolving cross-file identities."""
    fields = "schema_version scopes rules"
    data = _record(value, fields, "aliases", nested=fields + " aliases")
    schema = data["schema_version"]
    if type(schema) is not int or schema != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema version: {schema!r}")
    for scope in _array(data["scopes"], empty=True):
        _scope(scope)
    for entry in _array(data["rules"], empty=True):
        rule = _record(
            entry,
            "scope work category priority locator evidence",
            "since until",
        )
        if rule["priority"] not in ("P1", "P2", "P3"):
            raise ValueError(f"Unknown priority: {rule['priority']}")
        if rule["category"] not in CATEGORIES:
            raise ValueError(f"Unknown category: {rule['category']}")
    for entry in _array(data.get("aliases", []), empty=True):
        alias = _record(entry, "work evidence", "id DOI")
        if ("id" in alias) == ("DOI" in alias):
            raise ValueError("Specify exactly one alias key or DOI")
    return data
