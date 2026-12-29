"""Replay the sampling calculation in the instrument guide."""

import re
from pathlib import Path

import numpy as np


def test_ambient_sampling_guide(capsys):
    """Check both weighted fractions before and after removing coarse dust."""
    page = (
        Path(__file__).resolve().parents[1]
        / "docs/guide/data-model/measurements.md"
    )
    content = page.read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)\n```", content, re.DOTALL)
    (snippet,) = [
        block for block in blocks if "get_respirable_fraction" in block
    ]
    exec(compile(snippet, str(page), "exec"), {})  # noqa: S102
    rows = capsys.readouterr().out.splitlines()
    np.testing.assert_allclose(
        [[float(value) for value in row.split()] for row in rows],
        [[0.99525519, 0.02522244], [0.99623794, 0.97664254]],
        atol=1e-7,
        rtol=0,
    )
