"""Shared ICARTT 1001 decoding for NASA aerosol flight measurements."""

import hashlib
from dataclasses import dataclass
from datetime import date
from io import BytesIO
from itertools import islice
from pathlib import Path

import numpy as np
import polars as pl

from particula.data.measurement import Measurement, measurement
from particula.data.profile import digest
from particula.data.reader import ISSUE_SCHEMA


@dataclass
class FlightTable:
    """Unpacked measurements, QC codes, UTC scans and source metadata."""

    names: list[str]
    descriptions: list[str]
    comments: dict[str, str]
    values: np.ndarray
    flags: np.ndarray
    scans: pl.DataFrame
    manifest: dict

    def product(self, profile, grids, columns, **metadata) -> Measurement:
        """Bind science fields to source scans and their provenance."""
        manifest = {
            **self.manifest,
            **metadata,
            "profile": profile,
            "profile_sha256": digest(profile),
            "grids": grids,
        }
        return measurement(
            self.scans.with_columns(*columns).lazy(),
            pl.DataFrame(schema=ISSUE_SCHEMA).lazy(),
            manifest,
        )


def _header(stream):
    """Parse the ICARTT header and check channel order and scale factors."""
    first = stream.readline().decode("ascii").strip().split(",")
    if len(first) != 2 or first[1].strip() != "1001":
        raise ValueError("Expected an ICARTT 1001 flight file")
    length = int(first[0])
    if length < 13:
        raise ValueError("Incomplete ICARTT header")
    lines = [
        line.decode("latin1").strip() for line in islice(stream, length - 1)
    ]
    if len(lines) != length - 1 or not lines[-1]:
        raise ValueError("Incomplete flight header")
    n = int(lines[8])
    names = [s.strip() for s in lines[-1].split(",")]
    descriptions = lines[11 : 11 + n]
    if (
        n <= 0
        or len(names) != n + 1
        or names[0] != lines[7].split(",")[0].strip()
        or len(set(names)) != len(names)
        or [s.split(",")[0].strip() for s in descriptions] != names[1:]
    ):
        raise ValueError("AMP channel names and definitions disagree")
    comments = dict(
        line.split(":", 1) for line in lines[11 + n : -1] if ":" in line
    )
    required = {"LLOD_FLAG", "ULOD_FLAG", "DATA_INFO", "REVISION"}
    if not required.issubset(comments):
        raise ValueError("Missing AMP QC, measurement or revision metadata")
    scales, missing = (
        np.array([float(v) for v in line.split(",")]) for line in lines[9:11]
    )
    if (
        scales.size != n
        or missing.size != n
        or not np.isfinite(scales).all()
        or (scales <= 0).any()
        or not np.isfinite(missing).all()
    ):
        raise ValueError("Invalid AMP scale or missing-value declarations")
    day = date(*[int(v) for v in lines[5].split(",")[:3]])
    return names[1:], descriptions, comments, scales, missing, day, lines


def read_flight_table(path: str | Path) -> FlightTable:
    """Decode ICARTT 1001 channels and apply scale factors after flagging.

    Args:
        path: Local flight file with elapsed seconds on its UTC clock.

    Returns:
        A flight table with one row per scan and one column per dependent
        channel. Flagged values are NaN. Codes distinguish missing (1),
        below detection (2) and above detection (3) from valid data (0).
    """
    path = Path(path)
    content = path.read_bytes()
    stream = BytesIO(content)
    names, descriptions, comments, scales, missing, day, lines = _header(stream)
    # Track physical source lines even when the file contains empty rows.
    line_numbers: list[int] = []
    header_lines = content.count(b"\n", 0, stream.tell())

    def records():
        """Yield nonblank data rows and record their original line numbers."""
        for number, line in enumerate(stream, header_lines + 1):
            if line.strip():
                line_numbers.append(number)
                yield line

    clock = lines[7].lower()
    if not ("sec" in clock and ("midnight" in clock or "utc" in clock)):
        raise ValueError("Expected an ICARTT elapsed-seconds flight clock")
    raw = np.loadtxt(records(), delimiter=",", comments=None, ndmin=2)
    if raw.shape[1] != len(names) + 1 or not np.isfinite(raw).all():
        raise ValueError("Invalid AMP flight table")
    seconds, values = raw[:, 0], raw[:, 1:]
    if np.any(seconds < 0):
        raise ValueError("Invalid seconds since UTC midnight")
    stamps = np.datetime64(day, "ns") + np.rint(seconds * 1e9).astype(
        "timedelta64[ns]"
    )
    low, high = float(comments["LLOD_FLAG"]), float(comments["ULOD_FLAG"])
    flags = np.select(
        [values == missing, values == low, values == high], [1, 2, 3], 0
    )
    values *= scales
    values[flags != 0] = np.nan
    scans = pl.DataFrame(
        {
            "scan_id": np.arange(len(stamps), dtype=np.uint64),
            "time_utc": pl.Series(stamps).dt.replace_time_zone("UTC"),
        }
    ).with_columns(
        pl.lit(False).alias("repaired"),
        pl.Series("source_line_start", line_numbers, dtype=pl.UInt64),
        pl.Series("source_line_end", line_numbers, dtype=pl.UInt64),
    )
    manifest = {
        "source_format": "icartt",
        "source_name": path.name,
        "source_sha256": hashlib.sha256(content).hexdigest(),
        "revision": comments["REVISION"].strip(),
        "qc_codes": {
            "0": "valid",
            "1": "missing",
            "2": "below detection",
            "3": "above detection",
        },
        "source_channels": names,
        "scale_factors": scales.tolist(),
        "missing_values": missing.tolist(),
        "source_detection_flags": {"lower": low, "upper": high},
        "time_axis": lines[7],
        "campaign": lines[3],
        "instrument": lines[2],
        "data_info": comments["DATA_INFO"].strip(),
        "source_comments": [
            line
            for line in lines[11 + len(names) : -1]
            if line.startswith(
                (
                    "OTHER_COMMENTS:",
                    "UNCERTAINTY:",
                    "INSTRUMENT_INFO:",
                    "Lower Bounds:",
                    "Upper Bounds:",
                    "Mid points:",
                )
            )
        ],
        "scan_identity": ["source_sha256", "scan_id"],
    }
    return FlightTable(
        names, descriptions, comments, values, flags, scans, manifest
    )
