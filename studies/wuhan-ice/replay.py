"""Run the Wuhan calculation in a separate output directory."""

import subprocess
import sys
import time
from pathlib import Path


def run(command):
    """Save diagnostics for each stage, stopping on the first failure."""
    script, *args = command.split()
    log = "_".join([Path(script).stem, *args]) + ".log"
    start = time.monotonic()
    print(command, flush=True)
    with open(log, "w") as output:
        subprocess.run(
            [sys.executable, Path(__file__).with_name(script), *args],
            stdout=output,
            stderr=subprocess.STDOUT,
            check=True,
        )
    print(f"{time.monotonic() - start:.2f} s", flush=True)


if __name__ == "__main__":
    for script in [
        "profiles.py",
        "lidar.py",
        "reference.py",
        "table.py",
        "study.py pilot",
        "study.py full",
        "layered.py",
        "timing.py",
        "score.py",
        "late.py",
        "compare.py",
        "challenge.py",
        "vertical.py",
    ]:
        run(script)
