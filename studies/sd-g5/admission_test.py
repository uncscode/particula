"""G5d7 checks with published summaries and invented costs only."""

from math import nextafter
from statistics import mean, stdev

import admission
import pytest
from admission import Bound, decision
from feasibility import required


def test_s2():
    """Recover count scenarios from the two independent 32-path screens."""
    sizes = []
    for family in (1, 896):
        for singles in (11, 18):
            counts = [1] * singles + [2] * (32 - singles)
            sizes.append(required(stdev(counts), mean(counts) * 0.0025, family))
    rows = list(admission.scenarios())
    assert [r[0] for r in rows] == sizes == [52176, 75560, 220575, 319433]
    assert [r[1] for r in rows] == [204, 296, 862, 1248]
    assert [r[2] for r in rows] == pytest.approx(
        [1660.551360, 2409.427463, 7016.643490, 10158.667141], abs=1e-6
    )
    assert rows[2][3] == pytest.approx(-3596.371749, abs=1e-6)
    assert [r[4] for r in rows] == pytest.approx(
        [3152.469328, 4514.568392, 20379.516310, 33811.573463], abs=1e-6
    )
    assert [r[5] for r in rows] == ["unpriced"] * 2 + ["infeasible"] * 2


@pytest.fixture
def complete(monkeypatch):
    """Make a synthetic simultaneous case fit exactly including grace."""
    monkeypatch.setattr(admission, "OVERHEAD", 180)
    shape = (220575, 200, 201, 202, 203, 204, 205)
    return dict(
        reference=Bound(shape[:1], 1000),
        required=shape,
        candidate=Bound(shape[1:], 400),
        scoring=Bound(shape, 2000),
        draws=35840001,
        output_s=20,
        checks_passed=True,
    )


def test_boundary_and_failure(complete):
    """A failed check vetoes even a complete, affordable time table."""
    assert decision(**complete) == "fits"
    assert decision(**dict(complete, checks_passed=False)) == "unpriced"
    over = nextafter(20.0, 21.0)
    assert decision(**dict(complete, output_s=over)) == "over budget"
    for field in complete:
        assert decision(**dict(complete, **{field: None})) == "unpriced"


@pytest.mark.parametrize("seconds", [float("nan"), float("inf"), -1, 0, True])
def test_invalid_costs(complete, seconds):
    """Invalid charges cannot create headroom."""
    for field in ("reference", "candidate", "scoring"):
        bad = Bound(complete[field].sizes, seconds)
        assert decision(**dict(complete, **{field: bad})) == "unpriced"
    assert decision(**dict(complete, output_s=seconds)) == "unpriced"


def test_wrong_workload(complete):
    """Reject a timing fixture, a swapped pair and an under-resolved tail."""
    sizes = complete["required"]
    for change in (
        dict(scoring=Bound((220575,) + (128,) * 6, 10)),
        dict(candidate=Bound((201, 200, *sizes[3:]), 10)),
        dict(draws=20000),
        dict(required=sizes[:-1]),
        dict(checks_passed=1),
    ):
        assert decision(**(complete | change)) == "unpriced"
    for n in (52176, 75560):
        shape = (n, *sizes[1:])
        marginal = dict(
            required=shape,
            reference=Bound((n,), 100),
            scoring=Bound(shape, 100),
        )
        assert decision(**(complete | marginal)) == "unpriced"
