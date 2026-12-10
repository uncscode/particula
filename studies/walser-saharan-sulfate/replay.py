# %%
"""Regenerate the numerical study and compare its eight figures with the archived results."""

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REV = "1b5a238502a32ee5b4de1479fb457764edcc6f99"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkout", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    checkout = args.checkout.resolve()
    out = args.out.resolve()
    if (
        subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip()
        != REV
    ):
        raise ValueError("Use Particula revision 1b5a238502a32ee5b4de1479fb457764edcc6f99.")
    out.mkdir(parents=True, exist_ok=False)
    env = dict(
        os.environ,
        PYTHONPATH=str(checkout),
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        MPLBACKEND="Agg",
    )
    start = time.monotonic()

    def call(script, arguments, dest):
        with (out / (dest + ".log")).open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    str(HERE / script),
                    *map(str, arguments),
                    "--out",
                    str(out / dest),
                ],
                cwd=checkout,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    def first():
        for script, mode, dest in [
            ("study.py", "pilot", "pilot"),
            ("study.py", "full", "results"),
            ("constraints.py", "pilot", "heat-pilot"),
            ("constraints.py", "full", "heat"),
            ("optical.py", "pilot", "optics-pilot"),
            ("optical.py", "full", "optics"),
        ]:
            call(script, [mode], dest)

    first()
    opts = ["--optics", str(out / "optics" / "run.json")]

    def cloud():
        for mode, dest in [
            ("pilot", "cloud-pilot"),
            ("parity", "cloud-parity"),
            ("full", "cloud"),
            ("refine", "cloud-refine"),
        ]:
            call("cloud.py", [mode, *opts], dest)

    def feedback():
        for mode, dest in [
            ("pilot", "feedback-pilot"),
            ("full", "feedback"),
            ("high", "feedback-high"),
            ("blend", "feedback-blend"),
        ]:
            call("feedback.py", [mode, *opts], dest)

    def uncertainties():
        call("bounds.py", ["--optics", out / "optics"], "bounds")
        call("uncertainty.py", ["--n", "4096"], "uncertainty")

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda work: work(), [cloud, feedback, uncertainties]))
    for dest, settings in [
        ("power", []),
        ("power-confirm", ["--confirm", "--trials", "24000", "--seed", "861933"]),
        ("power-validation", ["--confirm", "--include-twelve", "--trials", "32000", "--seed", "522107"]),
    ]:
        call("source_power.py", ["--inputs", out, *settings], dest)
    subprocess.run(
        [sys.executable, str(HERE / "figures.py"), str(out)],
        cwd=checkout,
        env=env,
        check=True,
    )
    subprocess.run(
        [sys.executable, str(HERE / "campaign.py"), str(out)],
        cwd=checkout,
        env=env,
        check=True,
    )
    recorded = (HERE / "figure-checksums.txt").read_text().splitlines()
    for record in recorded:
        expected, name = record.split()
        with (out / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Regenerated figure differs: {name}")
    print(f"Verified {len(recorded)} figure checksums in {time.monotonic() - start:.1f} s.")


if __name__ == "__main__":
    main()
