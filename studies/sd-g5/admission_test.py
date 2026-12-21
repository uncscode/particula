"""G5d7 checks with published summaries and invented costs only."""

from fractions import Fraction
from math import cbrt, nextafter, pi
from statistics import mean, stdev

import admission
import pytest
from feasibility import required
from growth import DENSITY
from pilot import FILM, GAS, TAGS, UNIT, VOLUME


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
    assert admission.OVERHEAD == pytest.approx(179.72825965762604, abs=1e-12)
    assert [r[3] for r in rows] == pytest.approx(
        [1759.720381, 1010.844277, -3596.371749, -6738.395400], abs=1e-6
    )
    assert [r[4] for r in rows] == pytest.approx(
        [3152.469328, 4514.568392, 20379.516310, 33811.573463], abs=1e-6
    )
    assert [r[5] for r in rows] == ["unpriced"] * 2 + ["infeasible"] * 2


def test_mixed_lower_bound():
    """Even the smallest dry A+B product lies beyond the first cut."""
    volume = sum(UNIT / DENSITY[:2])
    radius_nm = 1e9 * cbrt(3 * volume / (4 * pi))
    assert radius_nm == pytest.approx(12.5992105)
    assert radius_nm > 12


def test_pure_upper_bound():
    """Neither pure class can exceed 15 nm even with all the film and vapor."""
    inventory = sum(FILM) + GAS[1] * VOLUME
    assert inventory == pytest.approx(4.16e-21, abs=1e-35)
    for species, core_volume in enumerate(UNIT / DENSITY[:2]):
        cores = sum(tag[species] for tag in TAGS)
        volume = cores * core_volume + inventory / DENSITY[2]
        radius_nm = 1e9 * cbrt(3 * volume / (4 * pi))
        assert radius_nm == pytest.approx(14.14076646)
        assert radius_nm < 15


@pytest.mark.parametrize(
    ("field", "value"),
    [("DRAWS", 1681), ("SIZES", (52176, 75560, 319433, 220575))],
)
def test_replay_scope(monkeypatch, field, value):
    """Reject short check draws and interchanged reference scenarios."""
    # The old decision() accepted prototype and short-call costs as bounds.
    assert not hasattr(admission, "decision")
    monkeypatch.setattr(admission, field, value)
    with pytest.raises(ValueError, match="workload"):
        list(admission.scenarios())


def test_wet_rule(monkeypatch):
    """Cheap wet work never promotes a conditional fixture to a bound."""
    for name in admission.WET:
        monkeypatch.setitem(admission.WET, name, 0.01)
    assert all(row[-1] == "unpriced" for row in admission.scenarios())
    monkeypatch.delitem(admission.WET, "grid")
    with pytest.raises(ValueError, match="wet"):
        list(admission.scenarios())


@pytest.mark.parametrize("seconds", [float("nan"), float("inf"), -1, 0, True])
def test_invalid_costs(monkeypatch, seconds):
    """Check both sets of summaries before reporting any decision."""
    monkeypatch.setitem(admission.FIXTURE, 319433, (1, 2, seconds))
    with pytest.raises(ValueError, match="timing"):
        next(admission.scenarios())
    monkeypatch.setitem(admission.WET, "base", seconds)
    with pytest.raises(ValueError, match="wet"):
        next(admission.scenarios())


def _synthetic_fits(
    *, overhead, wet, candidate, scoring, setup, output, passed
):
    # Test-only arithmetic. Overhead already contains reserve and kill grace.
    costs = (overhead, wet, candidate, scoring, setup, output)
    return (
        passed is True
        and all(type(s) in (int, float) and 0 < s < float("inf") for s in costs)
        and sum(map(Fraction, costs)) <= admission.LIMIT
    )


def test_synthetic_boundary():
    """Include incremental setup even if the other charges appear to fit."""
    costs = dict(
        overhead=180,
        wet=1000,
        candidate=400,
        scoring=2000,
        setup=1,
        output=19,
        passed=True,
    )
    assert _synthetic_fits(**costs)
    assert not _synthetic_fits(**dict(costs, passed=False))
    assert not _synthetic_fits(**dict(costs, output=nextafter(19.0, 20.0)))
    for field in costs:
        assert not _synthetic_fits(**(costs | {field: None}))
    assert not _synthetic_fits(**dict(costs, setup=float("nan")))
    # With S2 overhead the subtotal was 3599.728 s before one more second.
    assert not _synthetic_fits(
        **dict(costs, overhead=admission.OVERHEAD, output=20)
    )
