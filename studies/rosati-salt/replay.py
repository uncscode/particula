"""Recompute the Rosati comparison from digitized data on CUDA."""

import csv
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl

DATA = (
    Path(__file__).resolve().parents[2]
    / "website/public/study-data/rosati-salt"
)


REDUCED = {
    "forced193",
    "curves",
    "kinetic_traces",
    "nitrate",
    "design",
    "larger",
    "darkfit",
}


def plotted_rows(name, path):
    """Keep model rows in integration order, matching the plotted cases."""
    frame = pl.read_csv(path)
    if name == "larger":
        return frame.sort("OH")[[0, -1]]
    if name == "nitrate":
        return (
            frame.filter(pl.col("eligible"))
            .sort(["ss", "wet"])
            .unique("ss", keep="first", maintain_order=True)
        )
    if name == "darkfit":
        return frame.filter(mode="porous", window="3slow", start="free")
    if name == "design":
        return frame.filter(
            pl.col("model").is_in(["direct", "bounded0.001"]),
            t=2,
            J=3.6,
            wall=1,
            carry=0,
        )
    if name == "forced193":
        return frame.filter(
            (pl.col("fill") == 1)
            & (
                (
                    (pl.col("mode") == "porous")
                    & (pl.col("gamma") == 1)
                    & (pl.col("cal") == "reference")
                )
                | (
                    (pl.col("mode") == "delay")
                    & (pl.col("gamma") == 0.1)
                    & pl.col("cal").is_in(["early", "endpoint"])
                )
            )
        ).select("mode", "d", "gamma", "fill", "cal", "t", "gf")
    values = ["t", "Cl2", "HCl", "gf50", "gf200"]
    if name == "curves":
        return frame.filter(
            pl.col("case").is_in(["proxy", "bounded0.001", "direct"])
        ).select("case", *values)
    return frame.filter(tag="proxy", eta=0).select("tag", "eta", *values)


def verify(work):
    """Compare the plotted series and check their categorical keys."""
    with ZipFile(DATA / "figure-data.zip") as archive:
        for member in sorted(archive.namelist()):
            if not member.endswith(".csv"):
                continue
            path = work / member
            if path.stem in REDUCED:
                result = plotted_rows(path.stem, path).write_csv().splitlines()
            else:
                result = path.read_text().splitlines()
            saved = archive.read(member).decode().splitlines()
            for i, (a, b) in enumerate(
                zip(csv.reader(saved), csv.reader(result), strict=True), 1
            ):
                for x, y in zip(a, b, strict=True):
                    if x != y:
                        np.testing.assert_allclose(
                            float(x),
                            float(y),
                            rtol=1e-5,
                            atol=1e-7,
                            err_msg=f"{member} row {i}",
                        )
            print("Verified", member)


def main():
    """Compute particle growth before rebuilding gas exchange grids."""
    hashes = {
        "digitizations": (
            "60dd96d5084647ab14c82cfd161fc5de2798639ac7ca4b4c816ae9d8274bdda8"
        ),
        "calculations": (
            "ccce19820cd07923adb3fa21a42a3a47f484df6acbde5286d18328a6be0c95c3"
        ),
        "figure-data": (
            "0c8676dccd9d11242401faaf7d77295f618fc49f0b981cff016b495f2e212391"
        ),
    }
    for name, expected in hashes.items():
        path = DATA / f"{name}.zip"
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {path.name}")
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        for name in ("digitizations", "calculations"):
            with ZipFile(DATA / f"{name}.zip") as archive:
                archive.extractall(work)
        particles = work / "mechanisms"
        gas = work / "chlorine"
        env = dict(os.environ)
        env.update(
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            POLARS_MAX_THREADS="2",
        )
        paths = [
            str(work / "deep/lead"),
            *filter(None, [env.get("PYTHONPATH")]),
        ]
        env["PYTHONPATH"] = os.pathsep.join(paths)

        def run(folder, name, **params):
            subprocess.run(  # noqa: S603 - fixed scripts, pinned checksums
                [sys.executable, name + ".py"],
                cwd=folder,
                check=True,
                env=env | params,
            )

        run(gas, "device")
        run(work / "rh", "check")
        for n in ("129", "513"):
            run(particles, "models", N=n)
        for name in (
            "transfer",
            "paths",
            "transport",
            "forward",
            "forcing",
            "uncertainty",
            "joint",
            "diagnostics",
            "study",
            "check",
        ):
            run(particles, name)
        env.update(
            M=str(particles),
            PYTHONPATH=os.pathsep.join(
                [str(gas), str(particles), str(work / "alternatives"), *paths]
            ),
        )
        for name in (
            "dark/check",
            "prepare",
            "network",
            "fit",
            "ensemble",
            "gas",
            "scan",
            "channels",
            "darkfit",
            "partition",
            "chain",
            "rivals",
            "design",
            "kinetics_fit",
            "check",
            "boxreview/check",
            "boxreview/rival",
        ):
            run(gas, name)
        for grid in gas.glob("*.npz"):
            grid.rename(gas / "endpoint" / grid.name)
        run(gas / "endpoint", "parents")
        verify(work)


if __name__ == "__main__":
    main()
