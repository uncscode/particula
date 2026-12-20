"""Convert a contributor's BibTeX file to a new CSL JSON review draft."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from particula.citations import _records
from particula.citations._catalog import _identities

_ENTRY = re.compile(
    r"@(article|book|misc)\s*\{\s*([A-Za-z][A-Za-z0-9_.-]*)\s*,", re.I
)
_FIELD = re.compile(r"([A-Za-z][A-Za-z0-9_-]*)\s*=\s*")
_SPACE = re.compile(r"\s*")
_BETWEEN = re.compile(r"(?:\s+|%[^\n]*(?:\n|$))*")


def _value_end(text: str, pos: int) -> int:
    """Accept braced literals and decimal integers, rejecting bare macros."""
    number = re.compile(r"[0-9]+").match(text, pos)
    if number:
        return number.end()
    if text[pos : pos + 1] != "{":
        raise ValueError("Expected a braced literal or decimal integer")
    depth = 1
    escaped = False
    for i in range(pos + 1, len(text)):
        if text[i] == "\\":
            escaped = not escaped
            continue
        if escaped and text[i] in "{}":
            raise ValueError("Unsupported escaped literal brace")
        escaped = False
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    raise ValueError("Unclosed braced field")


def _fields_end(text: str, pos: int) -> int:
    """Return the closing entry brace after checking field names and values."""
    seen = set()
    while text[pos : pos + 1] != "}":
        field = _FIELD.match(text, pos)
        if field is None:
            raise ValueError("Expected a field name and equals sign")
        key = field[1].lower()
        if key in seen:
            raise ValueError(f"Duplicate BibTeX field: {key}")
        seen.add(key)
        pos = _SPACE.match(text, _value_end(text, field.end())).end()
        if text[pos : pos + 1] == "}":
            break
        if text[pos : pos + 1] != ",":
            raise ValueError("Expected a comma after a literal field")
        pos = _SPACE.match(text, pos + 1).end()
    return pos


def _check_entries(text: str) -> None:
    """Validate field structure before Pandoc can discard input evidence."""
    pos = _BETWEEN.match(text).end()
    while pos < len(text):
        entry = _ENTRY.match(text, pos)
        if entry is None:
            raise ValueError("Expected a braced @article, @book or @misc entry")
        pos = _SPACE.match(text, entry.end()).end()
        try:
            pos = _fields_end(text, pos)
        except ValueError as exc:
            raise ValueError(f"{entry[2]}: {exc}") from exc
        pos = _BETWEEN.match(text, pos + 1).end()


def import_draft(source: Path, destination: Path) -> None:
    """Publish candidate metadata for manual review."""
    if not destination.name.endswith(".draft.json"):
        raise ValueError("Choose a new *.draft.json review file")
    pandoc = shutil.which("pandoc")
    if pandoc is None:
        raise FileNotFoundError("Citation draft import requires Pandoc")
    raw = source.read_bytes()
    _check_entries(raw.decode("utf-8"))
    result = subprocess.run(  # noqa: S603
        [pandoc, "--fail-if-warnings", "-f", "bibtex", "-t", "csljson"],
        input=raw,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise ValueError(result.stderr.decode("utf-8", errors="replace"))
    rows = json.loads(result.stdout)
    seen = set()
    for row in rows:
        key = row.get("id", "")
        if key.casefold() in seen:
            raise ValueError(f"Duplicate citation key: {key}")
        seen.add(key.casefold())
        if row.get("type") == "":
            row["type"] = "document"
            print(
                f"{key}: generic record provisionally classified as document",
                file=sys.stderr,
            )
        try:
            _records.works([row])
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from exc
    if not rows:
        raise ValueError("No bibliography entries found")
    _identities({row["id"]: row for row in rows}, [])
    payload = json.dumps(rows, indent=2, ensure_ascii=False) + "\n"
    with NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        staged.write_bytes(payload.encode("utf-8"))
        os.link(staged, destination)
    finally:
        staged.unlink(missing_ok=True)
    print(
        "Compare every field against the source. Pandoc may normalize "
        "or omit BibTeX fields.",
        file=sys.stderr,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        import_draft(args.source, args.destination)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
