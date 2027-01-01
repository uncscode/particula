"""Short regressions for the two independent collection experiments."""

import numpy as np
import pytest
from scipy.linalg import expm
from scripts.coagulation_validation.collection import (
    native,
    observe,
    reference,
    standalone,
)
from scripts.coagulation_validation.collection_report import score, summarize


def test_constant_death_chain():
    """Compare the archived direct race with the exact finite number law."""
    number = np.arange(1, 25)
    rate = 0.04 * number * (number - 1)
    probabilities = expm(np.diag(rate[1:], -1) - np.diag(rate))[-1]
    rows = list(summarize())
    for quantity, exact in (
        ("number", probabilities @ number),
        ("variance", probabilities @ (number - probabilities @ number) ** 2),
    ):
        row = next(
            r
            for r in rows
            if r["law"] == "constant"
            and r["arm"] == "reference"
            and r["metric"] == quantity
        )
        assert abs(row["estimate"] - exact) < 4 * row["se"]
    assert score(0.6, 0.3, 1) == "pass"
    assert score(1.1, 0.3, 1) == "unresolved"
    assert score(1.4, 0.3, 1) == "fail"


@pytest.mark.parametrize("settling", [False, True])
def test_binary_work(settling):
    """Replay both laws and check event accounting at each cap."""
    for cap in (1, 2, 4, 8):
        result = observe(native(2854, settling, cap))
        assert 0 < result["jumps"] <= result["mergers"] <= cap * result["jumps"]
        if settling and cap == 8:
            # Eight (1,4) pairs, then at most eight (1,5). No larger pair.
            assert result["mergers"] == 8 * result["jumps"]
            assert result["tail"] == 0
    for history in (
        reference(2854, settling),
        standalone(2854, settling, 16, 8),
    ):
        row = observe(history)
        assert row["number"] == sum(
            row[k] for k in ("one", "two", "four", "eight")
        )
        assert row["cdf1"] <= row["cdf2"]


def test_repeated_collection():
    """One coarse pairing can turn a four-unit collector into a six."""
    size, count, _ = next(standalone(0, True, 2, 2))
    assert count[np.isclose(size, 6)].sum() == 2
    assert count.sum() == 18


def test_settling_cap_eight_chain():
    """Check the saved counts against the exact three-state settling law."""
    # One jump consumes eight unlike pairs. The collector grows from
    # volume 4 to 5, then 6, leaving only equal-speed drops.
    r4, r5 = np.cbrt([4.0, 5.0])
    first = 16 * 8 * 0.08 / 8
    second = (
        8 * 8 * 0.08 / 8 * (1 + r5) ** 3 * (r5 - 1) / ((1 + r4) ** 3 * (r4 - 1))
    )
    generator = np.array([[-first, first, 0], [0, -second, second], [0, 0, 0]])
    probability = expm(generator)[0]  # one second
    counts = np.array([24, 16, 8])
    mean = probability @ counts
    rows = {
        row["metric"]: row
        for row in summarize()
        if row["law"] == "settling" and row["arm"] == "cap-8"
    }
    for name, value in (
        ("number", mean),
        ("variance", probability @ (counts - mean) ** 2),
    ):
        assert abs(rows[name]["estimate"] - value) < 4 * rows[name]["se"]
    for name in ("cdf1", "cdf2", "eight", "tail"):
        assert rows[name]["estimate"] == rows[name]["se"] == 0
