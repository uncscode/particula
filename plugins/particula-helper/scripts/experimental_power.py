"""Run the paired-size power example from the selected Particula installation."""

import json
from runpy import run_path

from particula_docs import documentation_path


def main():
    """Print predictions and design results without requiring a display."""
    example = (
        documentation_path()
        / "studies/examples/experimental-design/coagulation.py"
    )
    if not example.is_file():
        raise SystemExit(
            "This example requires a Particula installation with "
            "particula.experimental_design and its matching documentation."
        )
    result = run_path(str(example))["simulate"]()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
