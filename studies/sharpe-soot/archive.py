"""Read only the selected Cheng et al. (2024) Zenodo archive members.

The three byte ranges are sufficient for every field in this study. The rest
of data.zip contains unrelated measurements. Range hashes, member names,
bounds and ZIP checksums are verified before using the data.
"""

import argparse
import hashlib
import re
import shutil
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from fields import FIELDS

URL = "https://zenodo.org/records/13798865/files/data.zip"
SIZE = 983833098
RANGES = (
    (
        "prefix.bin",
        0,
        98411161,
        "999f8f43f5601e7bc3cc15910b9b26f3111fb3d0fb34dc1ef63351e876ff4c5f",
    ),
    (
        "smps.bin",
        98411162,
        98427632,
        "7b628113f3791d2da1c2d3357a74e725283f9d81d58f0cbe40cf1e795b4994fd",
    ),
    (
        "directory.bin",
        983317383,
        SIZE - 1,
        "c285151acc91113c7cf58f4aab624e802386ede67bf9f9261fed22004eea5d36",
    ),
)
PROCESSED = ("093", "097", "103", "107", "111", "112", "113")
PAIRS = {"093": "094", "097": "095", "103": "104", "107": "106"}


def ranges(cache, fetch):
    """Use saved ranges, a local data.zip or explicit HTTP requests."""
    cache.mkdir(parents=True, exist_ok=True)
    for name, start, end, expected in RANGES:
        path = cache / name
        if not path.exists():
            if (cache / "data.zip").is_file():
                with (cache / "data.zip").open("rb") as f:
                    f.seek(start)
                    data = f.read(end - start + 1)
            elif fetch:
                req = urllib.request.Request(  # noqa: S310 (fixed Zenodo HTTPS)
                    URL, headers={"Range": f"bytes={start}-{end}"}
                )
                with urllib.request.urlopen(req, timeout=120) as r:  # noqa: S310
                    if (
                        r.status != 206
                        or r.headers["Content-Range"]
                        != f"bytes {start}-{end}/{SIZE}"
                    ):
                        raise ValueError(
                            "Expected a byte range. Supply data.zip locally."
                        )
                    data = r.read(end - start + 2)
            else:
                raise FileNotFoundError(
                    "Provide data.zip, cached ranges, or --fetch"
                )
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Invalid source for {name}")
            path.write_bytes(data)
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Invalid cache file {path}")
        yield start, path


def extract(cache, out, fetch=False):
    """Recreate a sparse ZIP in temporary storage. Read trusted names only."""
    selected = set(FIELDS) | {
        "190309" + k for k in (*PROCESSED, *PAIRS.values())
    }
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    with tempfile.TemporaryFile() as buf:
        for start, path in ranges(cache, fetch):
            buf.seek(start)
            with path.open("rb") as f:
                shutil.copyfileobj(f, buf)
        with ZipFile(buf) as z:
            for entry in z.infolist():
                p = PurePosixPath(entry.filename)
                if p.as_posix() == "data/0906RBB_2.txt":
                    name = p.name
                elif entry.is_dir() or p.parts[:2] not in (
                    ("data", "09052017"),
                    ("data", "09062017"),
                ):
                    continue
                elif p.name in {f"F532_190309{k}.mat" for k in PROCESSED}:
                    name = p.name
                elif p.parent.name.removeprefix(
                    "532_"
                ) in selected and re.fullmatch(
                    r"(532_\d{9}(\.hdr|_a\d{3}\.xim)|STACKLab_\d+\.txt)", p.name
                ):
                    name = p.parent.name + "_" + p.name
                else:
                    continue
                if (
                    entry.header_offset + entry.compress_size > RANGES[1][2]
                    or name in seen
                ):
                    raise ValueError(f"Unexpected member {p}")
                (out / name).write_bytes(z.read(entry))
                seen.add(name)
    print(f"Extracted {len(seen)} checked members")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    extract(args.cache, args.out, args.fetch)
