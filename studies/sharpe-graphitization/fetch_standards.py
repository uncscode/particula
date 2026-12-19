"""Optional range download for Fraund et al.'s 12 Stage C short scans.

The complete OSF ZIP is accepted directly by extract.py. This alternative
avoids downloading unrelated samples. It checks the CRC of each entry and
a joint SHA-256 over every selected header and frame before writing.
"""

import argparse
from hashlib import sha256
from pathlib import Path
from shutil import which
from subprocess import check_output
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from standards import STAGE_C

URL = "https://osf.io/download/7zvfa/"
SIZE = 4246179140
TAIL = 1048576


def request(start, stop):
    """Require a bounded range from the pinned public archive."""
    curl = which("curl")
    if curl is None:
        raise RuntimeError("Install curl or use the complete standards file.")
    if not 0 <= start < stop <= SIZE or stop - start > 9 * 1024**2:
        raise ValueError((start, stop))
    data = check_output(  # noqa: S603
        [
            curl,
            "-fLsS",
            "--max-time",
            "90",
            "--retry",
            "2",
            "--max-filesize",
            str(stop - start),
            "--range",
            f"{start}-{stop - 1}",
            URL,
        ]
    )
    if len(data) != stop - start:
        raise ValueError("Range response incomplete. Use the full ZIP.")
    return data


class Blocks:
    """Expose the tail and one selected region as a seekable ZIP file."""

    def __init__(self, tail):
        """Start at byte zero with only the central directory in memory."""
        self.tail = tail
        self.position = 0

    def seek(self, offset, whence=0):
        """Set a position in the original archive."""
        self.position = (0, self.position, SIZE)[whence] + offset
        return self.position

    def tell(self):
        """Return the absolute position in bytes."""
        return self.position

    def seekable(self):
        """Support random access for the ZIP reader."""
        return True

    offset = 0
    block = b""

    def read(self, size=-1):
        """Read selected entries directly, with the index in the tail."""
        position = self.tell()
        if position >= SIZE - TAIL:
            stop = SIZE if size < 0 else min(position + size, SIZE)
            self.seek(stop)
            return self.tail[position - SIZE + TAIL : stop - SIZE + TAIL]
        i = position - self.offset
        if i < 0 or size < 0 or i + size > len(self.block):
            raise ValueError("Unexpected read outside the selected scan.")
        self.seek(position + size)
        return self.block[i : i + size]


def collect():
    """Read one contiguous block per scan and preserve exact entry paths."""
    tail = request(SIZE - TAIL, SIZE)
    stream = Blocks(tail)
    with ZipFile(stream) as index:
        infos = index.infolist()
    prefix = "NH4SO4+Sucrose(complete)/"
    names = sorted(
        x.filename
        for x in infos
        if x.filename.startswith(prefix)
        and "/Stage C/ShortStack" in x.filename
        and x.filename.endswith(".hdr")
    )
    if len(names) != 12:
        raise ValueError("Unexpected selection in the OSF archive.")
    content = {}
    digest = sha256()
    for header in names:
        entries = sorted(
            [
                x
                for x in infos
                if x.filename.startswith(header[:-4] + "_")
                and x.filename.endswith(".xim")
            ],
            key=lambda x: x.filename,
        )
        entries.insert(0, next(x for x in infos if x.filename == header))
        start = min(x.header_offset for x in entries)
        stop = max(x.header_offset + x.compress_size for x in entries) + 512
        stream.block = request(start, stop)
        stream.offset = start
        with ZipFile(stream) as source:
            for entry in entries:
                raw = source.read(entry.filename)
                digest.update(raw)
                content[entry.filename] = raw
        print(header, flush=True)
    if digest.hexdigest() != STAGE_C:
        raise ValueError("The standards differ from the study inputs.")
    return content


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    destination = cli.parse_args().output
    files = collect()
    with ZipFile(destination, "x") as archive:
        for name, payload in files.items():
            archive.writestr(ZipInfo(name), payload, compress_type=ZIP_DEFLATED)
