"""Extract the first complete WCB trajectory from Oertel et al. (2025)."""

import argparse
import csv
import hashlib
import json
import re
import shutil
import tarfile
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

URL = (
    "https://www.radar-service.eu/radar-backend/archives/"
    "ecgs4f56mp3ymjmt/versions/1/content"
)
DOI = "10.35097/ecgs4f56mp3ymjmt"
ARCHIVE_MD5 = "d8c4144b88538a6feab9e43eaefc3adf"
WATER = ("qv", "qc", "qr", "qi", "qs", "qg")
UNITS = {"time": b"hours", "alt": b"m", "p": b"hPa", "t": b"K"}
UNITS.update(dict.fromkeys(WATER, b"kg kg-1"))
COLUMNS = ("time", "alt", "p", "t", *WATER)
MEMBER = re.compile(r"PPE_WCB_trajs_ID(\d{3})\.nc$")


def digest(path, algorithm):
    """Return a file digest without reading an entire member into memory."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, algorithm).hexdigest()


def qualifies(track):
    """Check all hourly forcing values and 600 hPa ascent within 48 hours."""
    if not np.isfinite(track).all() or np.any(track == np.float32(9.96921e36)):
        return False
    pressure, temperature = track[:, 2:4].T
    water = track[:, 4:]
    if (pressure <= 0).any() or (temperature <= 0).any():
        return False
    if (water < 0).any() or (water.sum(axis=1) >= 1).any():
        return False
    return any(
        pressure[i] - pressure[i + 1 : i + 49].min() >= 600
        for i in range(len(pressure) - 1)
    )


def first_track(path):
    """Read only requested source columns from each ascending ntra index."""
    with netcdf_file(path, mmap=True, maskandscale=True) as dataset:
        return _select_track(dataset)


def _select_track(dataset):
    """Release mapped NetCDF variable views before closing the dataset."""
    variables = dataset.variables
    for key, units in UNITS.items():
        dims = ("time",) if key == "time" else ("ntra", "time")
        if variables[key].units != units or variables[key].dimensions != dims:
            raise ValueError(f"Unrecognized units or dimensions for {key}")
    hours = variables["time"][:].astype(float)
    if not np.array_equal(hours, np.arange(-10, 59)):
        raise ValueError("Expected 69 hourly samples centered on ascent onset")
    for index in range(dataset.dimensions["ntra"]):
        track = np.column_stack(
            [
                hours,
                *(
                    np.ma.filled(variables[key][index].astype(float), np.nan)
                    for key in COLUMNS[1:]
                ),
            ]
        )
        if qualifies(track):
            return index, track
    return None


def extract_members(stream, destination):
    """Select in ascending member order with bounded temporary disk use."""
    expected = 0
    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            match = MEMBER.fullmatch(Path(member.name).name)
            if not member.isfile() or not match:
                continue
            if int(match[1]) != expected:
                raise ValueError(
                    "Expected ensemble members in ascending ID order"
                )
            with tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / Path(member.name).name
                with (
                    source.open("wb") as local,
                    archive.extractfile(member) as remote,
                ):
                    shutil.copyfileobj(remote, local, length=1024**2)
                if source.stat().st_size != member.size:
                    raise ValueError("Incomplete member")
                result = first_track(source)
                if result is not None:
                    index, track = result
                    destination.mkdir(parents=True, exist_ok=True)
                    selected = destination / "source.csv"
                    with selected.open("w", newline="") as csvfile:
                        writer = csv.writer(csvfile, lineterminator="\n")
                        writer.writerow(COLUMNS)
                        writer.writerows(track.tolist())
                    record = {
                        "doi": DOI,
                        "url": URL,
                        "archive_md5": ARCHIVE_MD5,
                        "member": source.name,
                        "member_sha256": digest(source, "sha256"),
                        "ntra_zero_based": index,
                        "source_csv_sha256": digest(selected, "sha256"),
                        "units": {k: v.decode() for k, v in UNITS.items()},
                        "replay_humidity_assumption": (
                            "Unarchived hail mass fraction is set to zero. "
                            "Vapor per kg dry air is a lower bound if hail "
                            "was present in the source simulation."
                        ),
                        "model_description": "https://doi.org/10.1002/qj.4986",
                        "license": "CC BY-NC-SA 4.0",
                    }
                    (destination / "source.json").write_text(
                        json.dumps(record, indent=2) + "\n"
                    )
                    return record
            expected += 1
    raise ValueError("No complete trajectory with the required ascent")


def main():
    """Read the original BagIt tar or a gzip prefix containing member zero."""
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--archive", type=Path, help="Complete RADAR BagIt tar")
    inputs.add_argument(
        "--prefix", type=Path, help="Prefix of the inner .tar.gz"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("docs/data/wcb-trajectory")
    )
    args = parser.parse_args()
    if args.prefix:
        with args.prefix.open("rb") as source:
            result = extract_members(source, args.output)
    else:
        if digest(args.archive, "md5") != ARCHIVE_MD5:
            raise ValueError("Archive does not match the RADAR deposit MD5")
        with tarfile.open(args.archive) as outer:
            member = outer.getmember(
                "10.35097-ecgs4f56mp3ymjmt/data/dataset/PPE_WCB_trajs.tar.gz"
            )
            with outer.extractfile(member) as source:
                result = extract_members(source, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
