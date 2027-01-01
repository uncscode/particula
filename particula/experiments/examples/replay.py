"""Run in a fresh directory with simulation.json and initial.aerosol."""

import sys
from pathlib import Path

from particula.recipes import run_simulation

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python replay.py SCIENTIFIC_SHA256")
    output = Path("replay")
    output.mkdir()
    history = run_simulation(
        Path("simulation.json").read_bytes(),
        aerosol="initial.aerosol",
        expected_sha256=sys.argv[1],
        output=output / "history.analysis",
    )
    print(history.metadata["source_identity"])
    print(history.arrays["time"])
