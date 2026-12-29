"""Replay the guide and handbook sampling-line calculations."""

import re
from pathlib import Path

import numpy as np
import pytest

_DOCS = Path(__file__).resolve().parents[1] / "docs"


def test_sampling_line_guide(capsys):
    """Check that the point concentrations are weighted before summing."""
    guide = _DOCS / "guide/data-model/measurements.md"
    section = guide.read_text(encoding="utf-8").split(
        "## Predict what reaches the counter", 1
    )[1]
    snippet = section.split("```python\n", 1)[1].split("```", 1)[0]
    exec(compile(snippet, str(guide), "exec"), {})  # noqa: S102
    assert capsys.readouterr().out.strip() == "[56.61 22.35  2.01] 80.97"


def test_handbook_sampling_factors(capsys):
    """Keep both printed examples and enforce the handbook's narrower range."""
    page = _DOCS / "theory/measurements/inlet-sampling.md"
    content = page.read_text(encoding="utf-8")
    state = {}
    blocks = re.findall(
        r"```python\n(.*?)\n```\s*```text\n(.*?)\n```", content, re.S
    )
    assert len(blocks) == 2
    for snippet, output in blocks:
        exec(compile(snippet, str(page), "exec"), state)  # noqa: S102
        assert capsys.readouterr().out.strip() == output.strip()

    factors = state["sampling_factors"]
    speed = (8 / 60000) / (np.pi * 0.010**2 / 4)
    for changes, expected in [
        ({"tube_length": 15}, [0.841, 0.733, 0]),
        ({"flow": 4}, [0.877, 0.853, 0]),
        ({"wind_speed": 8}, [0.920, 0.981, 0.258]),
        ({"wind_speed": speed}, [0.920, 0.899, 0.182]),
    ]:
        ratios = factors(
            np.array([10e-9, 3e-6, 10e-6]), extrapolate_small=True, **changes
        )
        np.testing.assert_allclose(
            np.prod(ratios, axis=0), expected, atol=0.0005
        )

    for length in (-1, np.nan, np.inf):
        with pytest.raises(ValueError, match="tube length"):
            factors(7e-6, tube_length=length)
    np.testing.assert_array_equal(factors(7e-6, tube_length=0)[2:], [1, 1])

    # Converting an isokinetic speed through L/min can round it upward.
    flow = 1.7 * np.pi * 0.010**2 / 4 * 60000
    equal = factors(10e-6, flow=flow, wind_speed=1.7)
    assert equal[0] == equal[1] == 1
    with pytest.raises(ValueError, match="Entry.*ratio"):
        factors(10e-6, flow=flow, wind_speed=1.7 - 1e-10)
    factors(7e-6, wind_speed=(5 - 1e-10) * speed)
    with pytest.raises(ValueError, match="Aspiration.*ratio"):
        factors(7e-6, wind_speed=(5 + 1e-10) * speed)
    with pytest.raises(ValueError, match="Aspiration.*ratio"):
        factors(7e-6, flow=4, wind_speed=8, extrapolate_small=True)
    with pytest.raises(ValueError, match="Entry.*ratio"):
        factors(7e-6, wind_speed=speed / 2)
    with pytest.raises(ValueError, match="Stokes"):
        factors(3e-6)
    with pytest.raises(ValueError, match="Stokes"):
        factors(10e-9)
