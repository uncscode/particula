"""Convert a contributor's BibTeX file to a new CSL JSON review draft."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from particula.citations import _records
from particula.citations._catalog import _identities


def import_draft(source: Path, destination: Path) -> None:
    """Publish candidate metadata for manual review."""
    if not destination.name.endswith(".draft.json"):
        raise ValueError("Choose a new *.draft.json review file")
    pandoc = shutil.which("pandoc")
    if pandoc is None:
        raise FileNotFoundError("Citation draft import requires Pandoc")
    result = subprocess.run(  # noqa: S603
        [pandoc, "--fail-if-warnings", "-f", "bibtex", "-t", "csljson"],
        input=source.read_bytes(),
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
    _records.works(rows)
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
