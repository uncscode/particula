"""Instantaneous warm collection for a single box on NumPy CPU.

Seifert and Beheng (2001), doi:10.1016/S0169-8095(01)00126-0, Eq. (4),
Eqs. (24)–(29) and Appendix A. See scripts/citation_coverage/sb2001.md
for the method table, calibration range and counting conventions.
"""

import math
from typing import NamedTuple

import numpy as np

from particula._citation_guard import native_real
from particula.citations._collection import mark

# Eq. (4) and following paragraph, converted from cm³, g and s.
THRESHOLD_MASS = 2.6e-10  # kg per drop
_CLOUD_COEFFICIENT = 9.44e9  # m³ kg⁻² s⁻¹
_RAIN_COEFFICIENT = 5.78  # m³ kg⁻¹ s⁻¹


class Tendency(NamedTuple):
    """Signed water [kg] and drop counts per kg dry air per second."""

    qc: float
    nc: float
    qr: float
    nr: float


class CollectionRates(NamedTuple):
    """Disjoint contributions to the four moment tendencies."""

    autoconversion: Tendency
    accretion: Tendency
    cloud_self_collection: Tendency
    rain_self_collection: Tendency


_ZERO = Tendency(0.0, 0.0, 0.0, 0.0)


def _scalar(value: float) -> np.float64:
    """Admit finite nonnegative real scalars representable in binary64."""
    if not native_real(value) or isinstance(value, np.ndarray):
        raise ValueError("Expected a real scalar")
    data = np.asarray(value)
    if data.dtype.kind not in "iuf" or data.itemsize > 8:
        raise ValueError("Expected a real scalar of at most 64 bits")
    result = np.float64(value)
    if not np.isfinite(result) or result < 0 or float(result) != data.item():
        raise ValueError("Expected a finite nonnegative binary64 value")
    return result


def collection_kernel(x: float, y: float) -> float:
    """Evaluate the symmetric Long polynomial in SB2001 Eq. (4).

    Args:
        x: First drop mass [kg], positive.
        y: Second drop mass [kg], positive.

    Returns:
        Pair collection kernel [m³/s]. Either drop at the separating mass
        selects the linear rain branch, regardless of their combined mass.

    Raises:
        ValueError: For invalid masses.
        FloatingPointError: For arithmetic outside binary64 range.
    """
    a, b = _scalar(x), _scalar(y)
    if a == 0 or b == 0:
        raise ValueError("Drop masses must be positive")
    with np.errstate(all="raise"):
        if a < THRESHOLD_MASS and b < THRESHOLD_MASS:
            kernel = _CLOUD_COEFFICIENT * (a * a + b * b)
        else:
            kernel = _RAIN_COEFFICIENT * (a + b)
    mark("coagulation.sb2001.kernel")
    return float(kernel)


def _similarity(cloud: np.float64, rain: np.float64) -> tuple[float, float]:
    """Return the full Eq. (25) multiplier and Eq. (29) accretion fit."""
    total = cloud + rain
    tau = rain / total
    fraction = cloud / total
    z = tau**0.68
    # Evaluate (1 - tau**0.68) / (1 - tau) even if tau rounds to 1.
    if rain > cloud:
        ratio = -np.expm1(0.68 * np.log1p(-fraction)) / fraction
    else:
        ratio = (1 - z) / fraction
    return 1 + 600 * z * fraction * ratio**3, (tau / (tau + 0.0005)) ** 4


def _cloud_rates(
    cloud: np.float64,
    drops: np.float64,
    rain: np.float64,
    density: np.float64,
    shape: np.float64,
) -> tuple[Tendency, Tendency, Tendency]:
    """Resolve cloud pair losses and sweep-up for a populated cloud."""
    mean = cloud / drops
    enhancement, efficiency = _similarity(cloud, rain)
    # Eq. (14) uses the untruncated gamma collision rate as the combined
    # cloud sink. Eq. (A.9) leaves a modeled residual after conversion,
    # distinct from the count of actual non-crossing pairs.
    combined = (
        _CLOUD_COEFFICIENT * density * cloud * cloud * (shape + 2) / (shape + 1)
    )
    transfer = (
        combined
        * (shape + 4)
        / (shape + 1)
        * mean
        * mean
        / (20 * THRESHOLD_MASS)
        * enhancement
    )
    births = transfer / THRESHOLD_MASS
    if 2 * births > combined:
        raise ValueError("Conversion exceeds the cloud number sink")
    conversion = Tendency(-transfer, -2 * births, transfer, births)
    cloud_self = Tendency(0.0, 2 * births - combined, 0.0, 0.0)
    accretion = _ZERO
    if rain:
        swept = _RAIN_COEFFICIENT * density * cloud * rain * efficiency
        accretion = Tendency(-swept, -swept / mean, swept, 0.0)

    return conversion, cloud_self, accretion


def collection_rates(
    *,
    qc: float,
    nc: float,
    qr: float,
    nr: float,
    dry_air_density: float,
    nu: float,
) -> CollectionRates:
    """Evaluate Appendix A at one state, without advancing time.

    Each category must have paired zeros or positive moments. Cloud water
    must be strictly below the rounded product of threshold mass and
    number. Rain water at or above its product qualifies directly. The
    four preceding binary64 values are ambiguous after rounding a new
    rain increment and are accepted unchanged. Larger deficits fail.
    Individual drop comparisons remain exact.

    The cloud self-collection term is the signed residual in (A.9).
    Only initially rain-free spectra with
    0.1–3 g/m³ and 8–20 µm mean radii informed the fits (p. 272).

    Args:
        qc: Cloud liquid water [kg/kg dry air].
        nc: Cloud drop count [1/kg dry air].
        qr: Rain liquid water [kg/kg dry air].
        nr: Rain drop count [1/kg dry air].
        dry_air_density: Positive dry mass per air volume [kg/m³].
        nu: Constant gamma exponent in cloud mass space [0, 3].

    Returns:
        Four signed process contributions in (qc, nc, qr, nr) order
        per second. Sum each component once. No density correction
        beyond the volume-to-dry-mass change of units is applied.

    Raises:
        ValueError: For invalid scalars, inconsistent categories or
            conversion exceeding the combined cloud number sink.
        FloatingPointError: For arithmetic outside binary64 range.
    """
    cloud, drops = _scalar(qc), _scalar(nc)
    rain, falling = _scalar(qr), _scalar(nr)
    density, shape = _scalar(dry_air_density), _scalar(nu)
    if density == 0 or shape > 3:
        raise ValueError("Require positive dry density and 0 <= nu <= 3")
    if (cloud == 0) != (drops == 0) or (rain == 0) != (falling == 0):
        raise ValueError("Water and count must vanish together per category")

    conversion = accretion = cloud_self = rain_self = _ZERO
    with np.errstate(all="raise"):
        if rain:
            boundary = THRESHOLD_MASS * falling
            # A first increment rounds water once and the reconstructed
            # boundary three times. See the method table for the bound.
            if rain < boundary and rain < math.nextafter(
                boundary, 0.0, steps=4
            ):
                raise ValueError("Rain mean mass is below the threshold")
            loss = _RAIN_COEFFICIENT * density * rain * falling
            rain_self = Tendency(0.0, 0.0, 0.0, -loss)
        if cloud:
            if cloud >= THRESHOLD_MASS * drops:
                raise ValueError("Cloud mean mass must be below the threshold")
            conversion, cloud_self, accretion = _cloud_rates(
                cloud, drops, rain, density, shape
            )

    # Only credit contributing branches after all four budgets succeed.
    if cloud:
        mark("coagulation.sb2001.cloud")
        if rain:
            mark("coagulation.sb2001.accretion")
    if rain:
        mark("coagulation.sb2001.rain")
    return CollectionRates(conversion, accretion, cloud_self, rain_self)
