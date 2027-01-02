"""Execute the statistical split, growth and rejoin guide on NumPy."""

import re
from pathlib import Path

import numpy as np


def test_statistical_host_guide():
    """Check that the two cells receive opposite air feedback."""
    root = Path(__file__).resolve().parents[1]
    page = root / "docs/guide/processes/statistical-host.md"
    blocks = re.findall(r"```python\n(.*?)\n```", page.read_text(), re.DOTALL)
    namespace = {}
    exec(compile("\n".join(blocks), str(page), "exec"), namespace)  # noqa: S102
    np.testing.assert_array_equal(namespace["trial"].cell_id, [17, 3])
    np.testing.assert_array_equal(
        np.sign(namespace["next_q"] - namespace["q"][-1]), [1, -1]
    )
    np.testing.assert_array_equal(
        np.sign(namespace["next_temp"] - namespace["temp"][-1]), [-1, 1]
    )
