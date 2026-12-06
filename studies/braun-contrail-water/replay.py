"""Replay the FT5 contrail study in an isolated output directory."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
IN_CHECKOUT = (REPOSITORY / "particula/__init__.py").is_file()
ARCHIVE = (REPOSITORY / "website/public/study-data/braun-contrail-water/study.zip"
           if IN_CHECKOUT else HERE.parent / "study.zip")
DEFAULT_OUTPUT = REPOSITORY / ".artifacts/braun-contrail-water" if IN_CHECKOUT else Path.cwd() / "braun-replay"
STAGES = ("prepare", "figures", "observations", "plume", "banks", "history-checks", "scattering", "refined", "optics", "power", "all")


def prepare(output, archive):
    """Verify and unpack the portable tables, and stage a run-local copy of source."""
    output.mkdir(parents=True, exist_ok=True)
    if output == HERE or HERE in output.parents:
        raise ValueError("Choose an output directory outside the study sources")
    with ZipFile(archive) as bundle:
        lines = bundle.read("SHA256SUMS").decode().splitlines()
        for line in lines:
            expected, name = line.split("  ", 1)
            path = Path(name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unexpected archive path {path}")
            data = bundle.read(name)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {name}")
            destination = output / path
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
    for source in HERE.rglob("*"):
        if (source.suffix in {".py", ".cu"} or source == HERE / "figures/toc.svg.in") and source.name != "replay.py":
            destination = output / source.relative_to(HERE)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("stage", choices=STAGES)
    args.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args.add_argument("--archive", type=Path, default=ARCHIVE)
    options = args.parse_args()
    out = options.output.resolve()
    prepare(out, options.archive.resolve())
    env = os.environ.copy()
    env.update(
        PYTHONPATH=os.pathsep.join(([str(REPOSITORY)] if IN_CHECKOUT else []) + [env.get("PYTHONPATH", "")]),
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        WARP_CACHE_PATH=str(out / ".warp-cache"),
        MPLCONFIGDIR=str(out / ".matplotlib"),
        MPLBACKEND="Agg",
    )

    def execute(script, *arguments):
        command = [sys.executable, str(out / script), *arguments]
        print(f"Running {script} {' '.join(arguments)}", flush=True)
        subprocess.run(command, cwd=(out / script).parent, env=env, check=True)

    def ensure_scattering():
        if not (out / "pulse/optics/angular-response.csv").exists():
            execute("pulse/optics/scattering.py")

    def ensure_banks():
        for kind, tag, bins, steps in [
            ("bank", "fine", 128, 4096),
            ("humidity", "humidity", 128, 4096),
            ("history", "history", 64, 3072),
        ]:
            if not (out / f"parcel/physics/{tag}.npz").exists():
                execute("parcel/physics/run.py", kind, "--device", "cuda", "--bins",
                        str(bins), "--steps", str(steps), "--prefix", tag)

    def optics():
        ensure_banks()
        ensure_scattering()
        execute("parcel/inverse/gas_witnesses.py")
        for name in ["refit", "refit_native", "refit_identical", "refit_mass"]:
            execute(f"pulse/optics/{name}.py")

    stage = options.stage
    if stage in ("figures", "all"):
        execute("replot.py")
        execute("pulse/optics/overview.py")
        execute("plume/replot.py", "--bounds-only")
    if stage in ("observations", "all"):
        for name in ["moments", "shared", "reading", "smooth", "calibration", "subchannel"]:
            execute(f"spectra/{name}.py")
        execute("tracer/extract.py", "--from-digits")
        execute("tracer/passage_water.py")
        execute("actual-blanks/blanks.py")
        execute("confidence/analysis.py")
    if stage in ("plume", "all"):
        execute("plume/study.py", "--pilot")
        for name in ["study", "transfer", "diagnose", "optical", "area", "replot"]:
            execute(f"plume/{name}.py")
    if stage == "banks":
        ensure_banks()
    if stage in ("history-checks", "all"):
        ensure_banks()
        execute("parcel/physics/run.py", "bank", "--device", "cuda", "--bins", "64",
                "--steps", "2048")
        execute("parcel/inverse/fit.py")
        execute("parcel/inverse/challenge.py")
        execute("parcel/physics/benchmark.py")
        execute("parcel/flight_checks.py")
        execute("parcel/thermal_check.py")
        execute("parcel/joint_closure.py")
    if stage == "scattering":
        execute("pulse/optics/scattering.py")
    if stage in ("optics", "all"):
        optics()
    if stage in ("refined", "all"):
        ensure_scattering()
        execute("pulse/optics/refined_refit.py")
        execute("pulse/optics/matched_figure.py")
    if stage in ("power", "all"):
        if not (out / "pulse/optics/refit-native-members.csv").exists():
            optics()
        for name in ["refitted_power", "raw_histogram", "source_power"]:
            execute(f"pulse/optics/{name}.py")
    print(f"Study files: {out}")


if __name__ == "__main__":
    main()
