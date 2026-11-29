"""Retrieve the original observations and verify the event files in an external cache."""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
FMI = (
    "https://fmi-opendata-radar-volume-hdf5.s3.eu-west-1.amazonaws.com/2024/02/16/fikan"
)


def load_manifest(relative):
    return json.loads((SOURCE / relative).read_text())


def matches(path, record):
    if "size" in record and path.stat().st_size != record["size"]:
        return False
    algorithm = "sha256" if "sha256" in record else "md5"
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, algorithm).hexdigest()
    if digest == record[algorithm]:
        return True
    if "canonical_values_sha256" in record:
        # The SMEAR API sometimes changes the order of otherwise identical columns.
        with path.open() as stream:
            rows = csv.DictReader(stream)
            columns = record["canonical_columns"]
            if sorted(rows.fieldnames or []) != columns:
                return False
            values = [[row[key] for key in columns] for row in rows]
        encoded = json.dumps(values, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest() == record["canonical_values_sha256"]
    return False


def fetch(directory, record, offline):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / record["name"]
    if path.exists():
        if not matches(path, record):
            raise ValueError(f"Checksum mismatch in cache: {path}")
        return path
    if offline:
        raise FileNotFoundError(f"Missing from offline cache: {path}")
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        pending = Path(tmp) / path.name
        subprocess.run(
            ["curl", "-fLsS", "--retry", "3", "--output", str(pending), record["url"]],
            check=True,
        )
        if not matches(pending, record):
            raise ValueError(
                f"Downloaded content differs from the pinned version: {path.name}"
            )
        pending.replace(path)
    return path


def extract_author(archive, directory):
    directory.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as event:
        for line in (SOURCE / "author-members.sha256").read_text().splitlines():
            sha256, name = line.split()
            dest = directory / name
            if dest.exists():
                if not matches(dest, {"sha256": sha256}):
                    raise ValueError(
                        f"Checksum mismatch in extracted event member: {dest}"
                    )
                continue
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                pending = Path(tmp) / name
                with event.open(f"data/{name}") as member, pending.open("wb") as out:
                    shutil.copyfileobj(member, out)
                if not matches(pending, {"sha256": sha256}):
                    raise ValueError(f"Checksum mismatch in archive member: {name}")
                pending.replace(dest)


def prepare(cache, offline=False):
    cache = cache.resolve()
    if cache.is_relative_to(SOURCE):
        raise ValueError("Choose a raw cache outside the analysis source directory")
    for record in load_manifest("author-sources.json"):
        path = fetch(cache, record, offline)
        if path.name == "data.zip":
            extract_author(path, cache / "event")
    for record in load_manifest("spectra/spectral-sources.json"):
        fetch(cache / "spectra", {**record, "name": record["filename"]}, offline)
    for record in load_manifest("wind-radar/winds/wind-sources.json"):
        fetch(cache / "wind", record, offline)
    for record in load_manifest("fmi-volumes.json"):
        fetch(cache / "fmi", {**record, "url": f"{FMI}/{record['name']}"}, offline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Validate a populated cache without network access",
    )
    args = parser.parse_args()
    prepare(args.cache, args.offline)
