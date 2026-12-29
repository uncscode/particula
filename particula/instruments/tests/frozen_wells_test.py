"""Independent checks for cumulative immersion activity."""

import math

import numpy as np
import pytest
from particula.instruments import ImmersionActivity, infer_immersion_activity


def _infer(**changes) -> ImmersionActivity:
    inputs = dict(
        sample_frozen=8,
        sample_wells=32,
        blank_frozen=1,
        blank_wells=32,
        well_volume_ul=50,
        suspension_volume_ml=8,
        air_volume_standard_l=27_000,
    )
    return infer_immersion_activity(**(inputs | changes))


def test_matched_blank():
    """One well represents 1/160 of the filter. Subtract means, not fractions."""
    result = _infer()
    assert result.sample_status == result.blank_status == "partial"
    assert result.standard_l_per_well == 168.75
    assert result.gross_mean_per_well == pytest.approx(math.log(32 / 24))
    assert result.blank_mean_per_well == pytest.approx(math.log(32 / 31))
    assert result.equivalents_per_standard_l == pytest.approx(
        math.log(31 / 24) / 168.75, rel=1e-14
    )
    assert result.compatible_with_zero is True


@pytest.mark.parametrize(
    ("k", "n", "j", "m", "low", "high"),
    [
        (8, 32, 1, 32, -0.568729770225, 3.640507263154),
        (0, 32, 1, 32, -1.200882279658, 0.809157009716),
        (32, 32, 1, 32, 10.982303106338, math.inf),
        (8, 32, 24, 32, -12.943108581104, -0.968970301856),
        (7, 22, 2, 15, -2.690289183084, 5.045278158649),
        (8, 32, 0, 32, -0.179333904395, 3.642836667266),
    ],
)
def test_count_limits(k, n, j, m, low, high):
    """Compare per 1000 standard L to direct binomial-tail bisection."""
    result = _infer(
        sample_frozen=k, sample_wells=n, blank_frozen=j, blank_wells=m
    )
    assert result.lower_per_standard_l * 1000 == pytest.approx(low, abs=1e-11)
    assert result.upper_per_standard_l * 1000 == pytest.approx(high, abs=1e-11)
    assert result.compatible_with_zero is (low <= 0 <= high)


def test_signed_difference_and_unequal_totals():
    """Keep excess blank activity even when the entire interval is negative."""
    zero = _infer(sample_frozen=0)
    assert zero.sample_status == "zero"
    assert zero.gross_mean_per_well == 0
    assert zero.equivalents_per_standard_l == pytest.approx(
        math.log(31 / 32) / 168.75
    )
    negative = _infer(blank_frozen=24)
    assert negative.equivalents_per_standard_l == pytest.approx(
        math.log(1 / 3) / 168.75
    )
    equal = _infer(blank_frozen=np.int64(2), blank_wells=np.uint32(8))
    assert equal.equivalents_per_standard_l == 0
    assert equal.compatible_with_zero is True


@pytest.mark.parametrize(
    ("changes", "scale"),
    [
        ({"air_volume_standard_l": 54_000}, 0.5),
        ({"well_volume_ul": 25}, 2),
        ({"suspension_volume_ml": 4}, 0.5),
        ({"dilution_factor": 10}, 10),
    ],
)
def test_air_basis(changes, scale):
    """Scale all three concentrations together, preserving per-well means."""
    original = _infer()
    changed = _infer(**changes)
    assert changed.standard_l_per_well == pytest.approx(168.75 / scale)
    assert changed.gross_mean_per_well == original.gross_mean_per_well
    assert changed.blank_mean_per_well == original.blank_mean_per_well
    for field in (
        "equivalents_per_standard_l",
        "lower_per_standard_l",
        "upper_per_standard_l",
    ):
        assert getattr(changed, field) == pytest.approx(
            scale * getattr(original, field)
        )


def test_saturated_sample():
    """No finite estimate when no liquid well survives."""
    saturated = _infer(sample_frozen=32)
    assert saturated.sample_status == "saturated"
    assert saturated.gross_mean_per_well is None
    assert saturated.blank_mean_per_well == pytest.approx(math.log(32 / 31))
    assert saturated.equivalents_per_standard_l is None
    assert saturated.upper_per_standard_l == math.inf
    assert saturated.compatible_with_zero is False

    high_blank = _infer(sample_frozen=32, blank_frozen=31)
    assert high_blank.lower_per_standard_l < 0
    assert high_blank.upper_per_standard_l == math.inf
    assert high_blank.compatible_with_zero is True


def _assert_unresolved(result):
    assert result.equivalents_per_standard_l is None
    assert result.lower_per_standard_l is None
    assert result.upper_per_standard_l is None
    assert result.compatible_with_zero is None


@pytest.mark.parametrize("sample", [0, 8, 32])
def test_saturated_blank(sample):
    """Even two saturated sets cannot identify the background."""
    result = _infer(sample_frozen=sample, blank_frozen=32)
    original = _infer(sample_frozen=sample)
    assert result.sample_status == original.sample_status
    assert result.gross_mean_per_well == original.gross_mean_per_well
    assert result.blank_status == "saturated"
    assert result.blank_mean_per_well is None
    _assert_unresolved(result)


@pytest.mark.parametrize(
    ("count", "flag"), [(None, "missing"), ("censored", "censored")]
)
def test_unreported_counts(count, flag):
    """Preserve the other side without silently assuming a zero blank."""
    measured = _infer(blank_frozen=0)
    assert measured.blank_status == "zero"
    assert measured.blank_mean_per_well == 0
    assert measured.equivalents_per_standard_l == pytest.approx(
        math.log(4 / 3) / 168.75
    )
    blank = _infer(blank_frozen=count, blank_wells=None)
    assert blank.blank_status == flag
    assert blank.blank_mean_per_well is None
    assert blank.gross_mean_per_well == measured.gross_mean_per_well
    _assert_unresolved(blank)
    sample = _infer(sample_frozen=count)
    assert sample.sample_status == flag
    assert sample.gross_mean_per_well is None
    assert sample.blank_mean_per_well == pytest.approx(math.log(32 / 31))
    _assert_unresolved(sample)


@pytest.mark.parametrize("side", ["sample", "blank"])
@pytest.mark.parametrize(
    "value",
    [
        -1,
        -9999,
        33,
        1.0,
        True,
        np.bool_(False),
        "1",
        np.nan,
        np.timedelta64(1, "ns"),
        [2],
    ],
)
def test_invalid_counts(side, value):
    """Reject out-of-range, noninteger and unrecognized missing markers."""
    with pytest.raises(ValueError, match=side):
        _infer(**{f"{side}_frozen": value})


@pytest.mark.parametrize("side", ["sample", "blank"])
@pytest.mark.parametrize("value", [-1, 0, None, 32.0, True, np.inf])
def test_invalid_totals(side, value):
    """Require a valid denominator for every exact count."""
    with pytest.raises(ValueError, match=side):
        _infer(**{f"{side}_wells": value})


@pytest.mark.parametrize(
    "name",
    [
        "air_volume_standard_l",
        "suspension_volume_ml",
        "well_volume_ul",
        "dilution_factor",
    ],
)
@pytest.mark.parametrize(
    "value", [-1, 0, np.nan, np.inf, True, "10", [10], np.timedelta64(1, "ns")]
)
def test_invalid_scale(name, value):
    """Check scale inputs even when a count is missing."""
    with pytest.raises(ValueError, match=name):
        _infer(blank_frozen=None, **{name: value})


def test_overflow_is_not_saturation():
    """An unrepresentable finite interval must not mimic a censored result."""
    with pytest.raises(ValueError, match="floating-point"):
        _infer(air_volume_standard_l=1e-308)
