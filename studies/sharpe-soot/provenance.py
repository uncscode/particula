"""Files outside the repository, in addition to the ranged ZIP in archive.py."""

import hashlib
import io
import json
import urllib.request
from pathlib import Path
from zipfile import ZipFile

AGENT = "Particula literature replay (github.com/uncscode/particula)"
SOURCES = Path(__file__).with_name("sources.json")


def verify(root, fetch=False):
    """Verify all published inputs before running any application on them."""
    root.mkdir(parents=True, exist_ok=True)
    for name, item in json.loads(SOURCES.read_text()).items():
        path = root / name
        if not path.is_file() and fetch:
            print(f"Fetching {name}", flush=True)
            url = item["url"]
            if not url.startswith("https://"):
                raise ValueError("Expected HTTPS")
            req = urllib.request.Request(  # noqa: S310 (pinned HTTPS)
                url,
                headers={"User-Agent": AGENT},
            )
            with urllib.request.urlopen(req, timeout=60) as stream:  # noqa: S310
                if "member" in item:
                    # Mendeley serves versioned data as a ZIP. The workbook
                    # checksum is fixed even when ZIP metadata changes.
                    with ZipFile(io.BytesIO(stream.read(2_000_000))) as z:
                        with z.open(item["member"]) as f:
                            data = f.read(item["bytes"] + 1)
                else:
                    data = stream.read(item["bytes"] + 1)
            if hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError(
                    f"Download mismatch for {name}, supply manually"
                )
            path.write_bytes(data)
        if not path.is_file():
            raise FileNotFoundError(f"Supply {path} or request --fetch")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != item["sha256"]:
                raise ValueError(f"Source mismatch for {name}")
