"""Exercise the synthetic comparison in the measurement guide."""

from pathlib import Path


def test_frozen_wells_guide():
    """Check the signed result and count interval at the printed precision."""
    page = (
        Path(__file__).resolve().parents[1]
        / "docs/guide/data-model/measurements.md"
    )
    section = page.read_text(encoding="utf-8").split(
        "## Interpret frozen wells", 1
    )[1]
    snippet = section.split("```python\n", 1)[1].split("```", 1)[0]
    namespace = {}
    exec(compile(snippet, str(page), "exec"), namespace)  # noqa: S102
    result = namespace["result"]
    assert result.standard_l_per_well == 168.75
    assert result.compatible_with_zero is True
    assert round(1000 * result.equivalents_per_standard_l, 3) == 1.517
    assert round(1000 * result.lower_per_standard_l, 3) == -0.569
    assert round(1000 * result.upper_per_standard_l, 3) == 3.641
