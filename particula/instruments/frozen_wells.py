"""Cumulative immersion activity from reported frozen-well counts.

Vali (2019), Eq. 4, gives the cumulative liquid transform
(https://doi.org/10.5194/amt-12-1219-2019). Creamean et al. (2025), Eq. 1,
normalize to sampled air (https://doi.org/10.5194/essd-17-6943-2025).
The matched-blank subtraction and count intervals are separate choices here.
"""

import math
from dataclasses import dataclass
from numbers import Real
from typing import Literal, NamedTuple

import numpy as np
from scipy.special import betaincinv

_Count = int | np.integer | Literal["censored"] | None
_Status = Literal["missing", "censored", "zero", "partial", "saturated"]


@dataclass(frozen=True)
class ImmersionActivity:
    """Signed result at one temperature, with air at 0 °C and 101.32 kPa.

    Attributes:
        sample_status: "missing", "censored", "zero", "partial" or "saturated".
        blank_status: Same flags for the independent matched blank. A saturated
            blank leaves the comparison unresolved.
        gross_mean_per_well: Sample equivalents per well, including background.
        blank_mean_per_well: Background equivalents per well.
        standard_l_per_well: Sampled standard liters represented by one well.
        equivalents_per_standard_l: Signed excess per standard liter.
        lower_per_standard_l: Lower pointwise count limit in the same units.
        upper_per_standard_l: Upper limit, infinite for a saturated sample
            with an unsaturated measured blank.
        compatible_with_zero: Whether the signed interval contains zero.

    Unavailable values are None, including means at saturation. A missing or
    censored report on either side, or a saturated blank, leaves both limits
    and compatibility unavailable.
    """

    sample_status: _Status
    blank_status: _Status
    gross_mean_per_well: float | None
    blank_mean_per_well: float | None
    standard_l_per_well: float
    equivalents_per_standard_l: float | None
    lower_per_standard_l: float | None
    upper_per_standard_l: float | None
    compatible_with_zero: bool | None


class _Wells(NamedTuple):
    status: _Status
    mean: float | None
    limits: tuple[float, float] | None


def _integer(value: int | np.integer, name: str) -> int:
    if isinstance(value, (bool, np.timedelta64)) or not isinstance(
        value, (int, np.integer)
    ):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _wells(frozen: _Count, total: int | np.integer | None, name: str) -> _Wells:
    """Transform a 97.5% equal-tailed Clopper-Pearson interval to means."""
    if total is not None:
        total = _integer(total, f"{name}_wells")
        if total <= 0:
            raise ValueError(f"{name}_wells must be positive")
    if frozen is None:
        return _Wells("missing", None, None)
    if isinstance(frozen, str) and frozen == "censored":
        return _Wells("censored", None, None)
    k = _integer(frozen, f"{name}_frozen")
    if total is None or not 0 <= k <= total:
        raise ValueError(f"Require 0 <= {name}_frozen <= {name}_wells")

    liquid = total - k
    tail = 0.0125
    # Invert on the less frequent outcome to avoid losing the small fraction
    # when subtracting a probability close to one.
    if k <= liquid:
        lower = -math.log1p(-betaincinv(k, liquid + 1, tail)) if k else 0.0
        upper = -math.log1p(-betaincinv(k + 1, liquid, 1 - tail))
    else:
        lower = -math.log(betaincinv(liquid + 1, k, 1 - tail))
        upper = (
            -math.log(betaincinv(liquid, k + 1, tail)) if liquid else math.inf
        )
    if not liquid:
        return _Wells("saturated", None, (lower, upper))
    mean = math.log1p(k / liquid)
    return _Wells("partial" if k else "zero", mean, (lower, upper))


def _positive(value: float, name: str) -> float:
    if isinstance(value, (bool, np.timedelta64)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def infer_immersion_activity(
    *,
    sample_frozen: _Count,
    sample_wells: int | np.integer | None,
    blank_frozen: _Count,
    blank_wells: int | np.integer | None,
    well_volume_ul: float,
    suspension_volume_ml: float,
    air_volume_standard_l: float,
    dilution_factor: float = 1.0,
) -> ImmersionActivity:
    """Infer cumulative immersion-active equivalents at one temperature.

    Use independent, equal-volume wells with Poisson allocation and a matched
    additive background under the same dilution and temperature history.
    Transform each frozen fraction f to -ln(1-f) before subtraction. Negative
    differences diagnose excess blank activity. No aerosol state is involved.

    Subtracting opposite endpoints of two exact 97.5% binomial intervals
    bounds the chance of reporting an interval that misses the true
    difference at 5% across all repeats at one temperature. This bound need
    not hold conditional on an unsaturated blank. It covers counting alone,
    excluding volume, recovery and blank variability across filters.

    Args:
        sample_frozen: Cumulative frozen count, None for missing or
            "censored" for a report without an exact count.
        sample_wells: Positive integer total, optional for unavailable counts.
        blank_frozen: Matched blank count with the same reporting conventions.
        blank_wells: Independent blank total, which may differ from the sample.
        well_volume_ul: Liquid volume of one well in microliters.
        suspension_volume_ml: Represented suspension before dilution in mL.
        air_volume_standard_l: Air sampled in standard liters at 0 °C and
            101.32 kPa. Convert ambient volumes before calling.
        dilution_factor: Final liquid volume divided by original volume.

    Returns:
        ImmersionActivity: Separate means and signed excess per standard liter.

    Raises:
        ValueError: For invalid counts, totals or nonpositive or nonfinite
            volumes or dilution factor, or unrepresentable results.
    """
    air = _positive(air_volume_standard_l, "air_volume_standard_l")
    well = _positive(well_volume_ul, "well_volume_ul")
    suspension = _positive(suspension_volume_ml, "suspension_volume_ml")
    dilution = _positive(dilution_factor, "dilution_factor")
    represented = _positive(
        air * (well / suspension) / 1000 / dilution, "standard_l_per_well"
    )
    sample = _wells(sample_frozen, sample_wells, "sample")
    blank = _wells(blank_frozen, blank_wells, "blank")

    estimate = lower = upper = compatible = None
    if sample.mean is not None and blank.mean is not None:
        estimate = (sample.mean - blank.mean) / represented
    if sample.limits and blank.limits and blank.mean is not None:
        sample_low, sample_high = sample.limits
        blank_low, blank_high = blank.limits
        lower = (sample_low - blank_high) / represented
        upper = (sample_high - blank_low) / represented
        compatible = lower <= 0 <= upper
        if not math.isfinite(lower) or (
            sample.mean is not None and not math.isfinite(upper)
        ):
            raise ValueError("Count limits exceed the floating-point range")

    return ImmersionActivity(
        sample.status,
        blank.status,
        sample.mean,
        blank.mean,
        represented,
        estimate,
        lower,
        upper,
        compatible,
    )
