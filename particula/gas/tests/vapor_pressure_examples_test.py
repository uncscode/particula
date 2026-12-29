"""Run each gas vapor pressure example as a standalone snippet."""

import inspect
import re
import textwrap
from math import exp

import pytest
from particula import gas

# Water at 100 °C in the tabulated Celsius/mmHg convention. Convert a
# conventional millimetre of mercury to Pa via density × gravity × height.
WATER_PA = (
    10 ** (8.07131 - 1730.63 / (100 + 233.426)) * 13595.1 * 9.80665 * 0.001
)
# Constant molar heat, using the temperature difference instead of reciprocals.
CONSTANT_HEAT_PA = 101325 * exp(
    40660 * (300 - 373.15) / (8.31446261815324 * 300 * 373.15)
)


@pytest.mark.parametrize(
    ("owner", "count", "expected"),
    [
        (gas.get_antoine_vapor_pressure, 1, WATER_PA),
        (gas.AntoineVaporPressureStrategy, 1, WATER_PA),
        (gas.AntoineVaporPressureBuilder, 2, WATER_PA),
        (gas.get_clausius_clapeyron_vapor_pressure, 1, CONSTANT_HEAT_PA),
    ],
)
def test_vapor_pressure_examples(owner, count, expected, capsys):
    """Check the calculated pressure and its rounded value in each example."""
    blocks = re.findall(r"``` *py[^\n]*\n(.*?)```", inspect.getdoc(owner), re.S)
    assert len(blocks) == count
    for block in blocks:
        namespace = {}
        exec(textwrap.dedent(block), namespace)  # noqa: S102
        assert namespace["pressure_pa"] == pytest.approx(expected, rel=1e-12)
        output = capsys.readouterr().out.strip()
        assert output == f"{expected:.0f} Pa"
        assert f"# {output}" in block
