"""Replay the Hyytiälä event from checked source observations in a separate directory."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from fetch_inputs import SOURCE, load_manifest, prepare

STAGES = ("observations", "transport", "inverse", "wind")


def replay(cache, output, stage, offline):
    cache, output = cache.resolve(), output.resolve()
    if output.is_relative_to(cache) or cache.is_relative_to(output):
        raise ValueError(
            "Use separate, non-overlapping raw-cache and replay directories"
        )
    if SOURCE.is_relative_to(output) or output.is_relative_to(SOURCE):
        raise ValueError("Choose a replay directory outside the published source")
    # The original calculations read their event tables alongside their scripts.
    # Mirror the source tree into the requested output to preserve that layout.
    stages = STAGES if stage == "all" else (stage,)
    if "observations" in stages:
        prepare(cache, offline)
    for path in SOURCE.rglob("*.py"):
        if path.name in ("replay.py", "fetch_inputs.py"):
            continue
        target = output / path.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)

    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    event, spectra = cache / "event", output / "spectra"
    radar = event / "radar.nc"
    inverse, regional = output / "autodiff", output / "wind-radar"
    column, winds = regional / "column", regional / "winds"

    def run(script, *args):
        print(f"Running {script} {' '.join(map(str, args))}", flush=True)
        subprocess.run(
            [sys.executable, str(output / script), *map(str, args)],
            cwd=output,
            env=env,
            check=True,
        )

    if "observations" in stages:
        run("extract.py", event, output)
        run("extract_radar.py", radar, output)
        run("wind_footprint.py", event, output)
        records = load_manifest("spectra/spectral-sources.json")
        raw_spectra = [cache / "spectra" / row["filename"] for row in records]
        minute_spectra = spectra / "minute-spectra.npz"
        run("spectra/extract_spectra.py", minute_spectra, *raw_spectra)
        run("spectra/refine_echo.py", spectra, *raw_spectra)
        run("spectra/slow_echo.py", minute_spectra, spectra)
        run("spectra/paired_motion.py", minute_spectra, spectra)
        run("spectra/check_spectra.py", minute_spectra, radar, event, spectra)
        run(
            "extract_fmi.py",
            output / "wind-footprints.csv",
            output / "fmi-source-cells.csv",
            "--local",
            cache / "fmi",
        )
        run(
            "summarize_fmi.py",
            output / "fmi-source-cells.csv",
            output / "wind-footprints.csv",
            output / "fmi-summary.json",
        )
        run(
            "wind-radar/fetch_sector.py",
            regional / "cband.npz",
            "--local",
            cache / "fmi",
        )
        run("wind-radar/column/column_test.py", spectra, column)
        run(
            "wind-radar/column/check_camera.py",
            output / "camera.npz",
            column / "camera-band-coverage.csv",
        )
        run(
            "wind-radar/column/check_units.py",
            minute_spectra,
            radar,
            column / "column-units.json",
        )
        run(
            "wind-radar/winds/wind_evidence.py",
            cache / "wind",
            winds,
            event / "sonde.txt",
            spectra / "slow-echo-fields.npz",
        )
        run("wind-radar/winds/three_beam.py", cache / "wind", winds)
    if "transport" in stages:
        for mode in ("reference", "pilot", "production"):
            run("study.py", mode)
        run("forward.py")
        run("challenges.py")
        run("small_pool.py", "--raw", event)
        for name in (
            "radar_forward",
            "measured_paths",
            "doppler_forward",
            "smooth_paths",
            "bounds",
            "conclusions",
        ):
            run(f"{name}.py")
    if "inverse" in stages:
        run("autodiff/fit.py", "--pilot", "--dest", inverse / "pilot")
        for name in ("fit", "diagnostics", "routing", "parent_size"):
            run(f"autodiff/{name}.py", "--dest", inverse)
    if "wind" in stages:
        for name in ("wind_test", "pattern_motion", "footprint", "source_contrast"):
            run(f"wind-radar/{name}.py", "--out", regional)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache",
        required=True,
        type=Path,
        help="External directory of primary observations",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="External replay directory"
    )
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use and verify previously downloaded files",
    )
    args = parser.parse_args()
    replay(args.cache, args.output, args.stage, args.offline)
