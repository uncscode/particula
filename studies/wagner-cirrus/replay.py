"""Recreate the Wagner comparisons in a separate output directory."""

import argparse
import csv
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen
from pathlib import Path
from zipfile import ZipFile

SOURCE = Path(__file__).resolve().parent
CLOUD = Path("cloud-extension")
MC = CLOUD / "monte-carlo"


def prepare(target, data):
    """Build replay inputs from the plot archive and three public sources."""
    if target == SOURCE or SOURCE in target.parents:
        raise ValueError(
            "Choose an output directory outside the source folder."
        )
    if target.exists() and any(target.iterdir()):
        raise ValueError("Preparation requires an empty output directory.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        scratch = Path(staging) / "study"
        scratch.mkdir()
        prepare_files(scratch, data)
        scratch.replace(target)


def download(url, checksum):
    """Read a public study input and verify its published-replay fingerprint."""
    with urlopen(url, timeout=120) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != checksum:
        raise ValueError(f"Unexpected source content at {url}")
    return content


def prepare_files(target, data):
    for script in SOURCE.rglob("*.py"):
        out = target / script.relative_to(SOURCE)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(script, out)
    with ZipFile(data) as archive:
        (target / "size.csv").write_bytes(archive.read("size.csv"))

    kit = download(
        "https://radar.kit.edu/radar-backend/archives/e4xhczc6s8ebypv5/versions/1/content",
        "699f1376421d0995f4e9be356daf7a153f08450c170a65ce566ae5af4a50861a",
    )
    with tarfile.open(fileobj=io.BytesIO(kit)) as tar:
        inner = tar.extractfile(
            "10.35097-e4xhczc6s8ebypv5/data/dataset/measurement_data.zip"
        ).read()
    states = {
        "pure_zeolites": "bare",
        "SOM-coated_zeolites_pristine": "pristine",
        "SOM-coated_zeolites_freeze-dried": "dried",
        "SOM-coated_zeolites_re-compacted": "compact",
    }
    with (
        ZipFile(io.BytesIO(inner)) as scans,
        (target / "spectra.csv").open("w", newline="") as f,
    ):
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["coating", "S_ice", "S_ice_max", "S_ice_min", "f_ice", "df_ice"]
        )
        for name, coating in states.items():
            with scans.open(f"Fig11/INKA_228K_{name}.dat") as scan:
                rows = csv.DictReader(
                    io.TextIOWrapper(scan, encoding="ascii"), delimiter="\t"
                )
                for row in rows:
                    writer.writerow(
                        [
                            coating,
                            *(
                                row[k]
                                for k in (
                                    "S_ice",
                                    "S_ice_max",
                                    "S_ice_min",
                                    "f_ice",
                                    "df_ice",
                                )
                            ),
                        ]
                    )
        with scans.open("Fig10/Ice-onsets_freeze-driedSOA.dat") as scan:
            rows = csv.DictReader(
                io.TextIOWrapper(scan, encoding="ascii"), delimiter="\t"
            )
            with (target / "organic-onsets.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, rows.fieldnames, lineterminator="\n")
                writer.writeheader()
                writer.writerows(
                    row for row in rows if 227 <= float(row["T_K"]) <= 229
                )

    ice = download(
        "https://atmos.washington.edu/ice_optical_constants/IOP_2008_ASCIItable.dat",
        "891d0e0690cc6c6ed2dfe81291fa20a3af177fa85ef93127c58c5f86d3c370af",
    )
    wavelengths = {0.550, 0.800, 0.810, 1.587, 1.613, 2.190, 2.220}
    with (target / CLOUD / "optics/index-knots.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["wavelength_um", "real_index", "imaginary_index"])
        for line in ice.decode("ascii").splitlines():
            values = line.split()
            if values and float(values[0]) in wavelengths:
                writer.writerow(values)

    aircraft = download(
        "https://www.pa.op.dlr.de/inca/data/data/inca_falcon_LaMP-data_2014-10-14.zip",
        "e71b9d22c1d88cae702e14af4aadf8a27ae79e0565bac3978a362cc50ee0ee18",
    )
    observations = target / CLOUD / "observations"
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "flight.zip"
        source.write_bytes(aircraft)
        subprocess.run(
            [
                sys.executable,
                str(observations / "benchmark.py"),
                "--extract-only",
                str(source),
            ],
            check=True,
        )
    for folder in ["results", CLOUD / "results", MC / "results"]:
        (target / folder).mkdir(exist_ok=True)
    (target / ".wagner-replay").write_text("Prepared paired-cloud study\n")


def compute(target, stage):
    """Run original analysis entry points in dependency order."""
    if not (target / ".wagner-replay").is_file():
        raise ValueError("Run the prepare stage first.")
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1")

    def run(script, *arguments):
        subprocess.run(
            [sys.executable, str(target / script), *map(str, arguments)],
            cwd=target, env=env, check=True,
        )

    if stage == "reference":
        for script in ["analysis", "challenges", "delay", "calibration", "certify",
                       "drift", "drift_cover", "witnesses", "instrument", "traverse"]:
            run(script + ".py", "results")
    elif stage == "aircraft":
        run(CLOUD / "observations/benchmark.py")
        run("power/aircraft/analyse.py")
    elif stage == "cloud":
        run("boxes.py", "results")
        run("inherited.py", "results")
        run("residence.py", "results")
        run(CLOUD / "cloud_parcel.py", CLOUD / "results")
        run(CLOUD / "exposure.py", CLOUD / "results")
        run(CLOUD / "summarize.py")
        run(CLOUD / "optics/radiation.py")
        run(CLOUD / "optics/summarize.py")
        run(CLOUD / "optics/shape.py")
        run(MC / "pulse/pulse.py")
        run(MC / "pulse/analyze.py")
    elif stage == "ensemble":
        run(MC / "spectral/build.py")
        for output, arguments in [
            ("production", []),
            ("refined", ["--n", 32, "--arms", "joint", "scan", "environment",
                         "--bins", 256, "--dt", 0.5]),
            ("repeat", ["--seeds", 1, "--arms", "joint", "finite_10L"]),
            ("confirmation", ["--confirm", "--arms", "joint"]),
        ]:
            run(MC / "ensemble.py", MC / f"results/{output}.csv.gz", *arguments)
        for output, arguments in [
            ("kinetic", []),
            ("kinetic-joint", ["--joint"]),
            ("kinetic-confirm", ["--joint", "--confirm"]),
            ("kinetic-refine", ["--n", 8, "--dt", 0.5]),
            ("kinetic-joint-refine", ["--n", 8, "--dt", 0.5, "--joint"]),
        ]:
            run(MC / "kinetic.py", MC / f"results/{output}.csv", *arguments)
        run(MC / "central.py")
        run(MC / "statistics_report.py")
    elif stage == "power":
        for script in ["mass-optics/power.py", "bank.py", "campaigns.py", "path_sensitivity.py"]:
            run(Path("power") / script)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "reference", "cloud", "ensemble", "power", "aircraft"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--data", type=Path, help="Compact figure-data.zip, for preparation")
    args = parser.parse_args()
    if args.stage == "prepare":
        if args.data is None:
            parser.error("Use --data to specify the study ZIP for preparation.")
        prepare(args.directory.resolve(), args.data)
    else:
        compute(args.directory.resolve(), args.stage)


if __name__ == "__main__":
    main()
