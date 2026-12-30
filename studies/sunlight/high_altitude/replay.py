"""Offline replay of the synthetic comparison and controls on one CPU."""

import argparse
import json
from pathlib import Path

from .comparison import matrix
from .controls import controls


def main():
    """Write new diagnostics only after the relevant numerical gates pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    directory = parser.parse_args().output
    directory.mkdir(parents=True, exist_ok=False)
    checks = controls()
    matrix(directory)
    (directory / "controls.json").write_text(
        json.dumps(checks, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
