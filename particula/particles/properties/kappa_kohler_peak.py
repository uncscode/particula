"""Critical saturation ratio and wet diameter for a constant-κ seed."""

from decimal import Context, Decimal, localcontext

import numpy as np
from numpy.typing import ArrayLike, NDArray

from particula.particles._property_citations import (
    activation_uses,
    property_query,
)


def _forward_peak(left, right, log_kappa, kelvin_ratio):
    """Return log saturation and wet/dry diameter at a candidate maximum."""
    # x = (D_wet / D_dry)^3 - 1 is the water volume per dry volume.
    # S increases when A / D_dry < F(x) = 3 κ (1+x)^(4/3) / [x (x+κ)].
    # Bisect in log(x) so neither tiny water layers nor large volumes
    # require forming x or subtracting nearly equal diameters.
    log_kelvin = np.log(kelvin_ratio)
    for _ in range(64):
        middle = (left + right) * 0.5
        log_slope = (
            np.log(3.0)
            + np.logaddexp(0.0, -middle)
            + np.logaddexp(0.0, middle) / 3
            - np.logaddexp(0.0, middle - log_kappa)
        )
        increasing = log_slope > log_kelvin
        left = np.where(increasing, middle, left)
        right = np.where(increasing, right, middle)
    log_water = (left + right) * 0.5
    growth = np.exp(np.logaddexp(0.0, log_water) / 3)
    log_ratio = kelvin_ratio / growth - np.logaddexp(0.0, log_kappa - log_water)
    return log_ratio, growth


def _precise_maximum(kappa, dry, length):
    """Resolve ambiguous peak ordering and float64 representation limits."""
    # For nearly equal peaks, even rounding the stationary locations
    # before comparing heights can reverse their order. Bisect in the
    # wet/dry diameter ratio g and round only the two final results.
    with localcontext(Context(prec=80)):
        k = Decimal.from_float(kappa)
        d = Decimal.from_float(dry)
        b = Decimal.from_float(length) / d
        if not k:
            return float(b.exp()), dry

        def peak(left, right):
            for _ in range(180):
                g = (left + right) / 2
                water = g**3 - 1
                if 3 * k * g**4 > b * water * (water + k):
                    left = g
                else:
                    right = g
            return b / g - (1 + k / water).ln(), g

        # For g >= 2, F < 4 κ / g². Use the same turning points as
        # the vectorized search, expressed here in diameter coordinates.
        upper = max(Decimal(2), 2 * (k / b).sqrt())
        if k > 18 + Decimal(288).sqrt():
            factor = k - 6 + ((k - 6) ** 2 - 24 * k).sqrt()
            inner = (1 + 6 * k / factor) ** (Decimal(1) / 3)
            outer = (1 + factor / 4) ** (Decimal(1) / 3)
            height, growth = max(peak(1, inner), peak(outer, max(outer, upper)))
        else:
            height, growth = peak(1, upper)
        return float(height.exp()), float(d * growth)


def _forward_maximum(kappa, kelvin_ratio):
    """Compare both possible maxima of the constant-κ curve."""
    log_kappa = np.log(kappa)
    # At log(x) = -1024, F exceeds every finite Kelvin ratio. At +2048
    # it is too small for the saturation ratio to round above unity.
    low, high = -1024.0, 2048.0
    # F decreases except between the two positive roots, if present, of
    # 2 x^2 - (κ - 6) x + 3 κ = 0. Only decreasing branches can give peaks.
    threshold = 18.0 + np.sqrt(288.0)
    split = kappa > threshold
    # The derivative can be nearly flat where the two turns coalesce.
    refine = np.isclose(kappa, threshold, rtol=1e-4, atol=0)
    right = np.full_like(kappa, high)
    if np.any(split):
        k = kappa[split]
        disc = np.sqrt(np.maximum(0, 1 - (36 / k) * (1 - 1 / k)))
        factor = 1 - 6 / k + disc
        right[split] = np.log(6 / factor)
    peak, growth = _forward_peak(low, right, log_kappa, kelvin_ratio)
    if np.any(split):
        # A branch without a stationary point returns a boundary value.
        # Compare heights before exponentiation and keep the matching size.
        left = log_kappa[split] + np.log(factor / 4)
        other, size = _forward_peak(
            left, high, log_kappa[split], kelvin_ratio[split]
        )
        # For very large κ the inner peak can be just above unity even
        # though both terms in log(S) are large. Resolve cancellation
        # and near ties before selecting the wet diameter.
        close = np.minimum(np.abs(peak[split]), np.abs(peak[split] - other))
        refine[split] |= close <= 1e-5 * kelvin_ratio[split]
        higher = other > peak[split]
        growth[split] = np.where(higher, size, growth[split])
        peak[split] = np.maximum(peak[split], other)
    return peak, growth, refine


@property_query()
def get_kappa_kohler_critical_saturation_ratio(
    kappa: ArrayLike, dry_diameter: ArrayLike, kelvin_diameter: ArrayLike
) -> tuple[float, float] | tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Find the global maximum of the equilibrium κ-Köhler curve.

    Args:
        kappa: Dimensionless nonnegative hygroscopicity, constant during growth.
        dry_diameter: Positive volume-equivalent dry particle diameter in m.
        kelvin_diameter: Positive diameter-basis Kelvin length in m, twice
            the Kelvin radius. Surface tension stays constant during growth.

    Returns:
        Critical saturation ratio over flat water and critical wet diameter
        in m, as two floats or two float64 arrays with the NumPy broadcast
        shape. For zero κ the ratio is exp(A / dry_diameter) at the dry
        diameter, where A is the Kelvin diameter. Near unity, rounding the
        ratio to float64 limits the precision of the inferred supersaturation.
        For large κ, the wet diameter can jump when two peaks exchange order.

    Raises:
        ValueError: For nonfinite, incompatible or out-of-domain inputs.
        FloatingPointError: If the peak ratio cannot be represented as a
            finite float64 above one or the wet diameter overflows.

    Examples:
        Convert the ratio to percent supersaturation for a 100 nm seed.

        >>> from particula.particles import get_kelvin_radius
        >>> length = 2 * get_kelvin_radius(0.072, 997, 0.01801528, 298.15)
        >>> ratio, wet = get_kappa_kohler_critical_saturation_ratio(
        ...     0.61, 100e-9, length
        ... )
        >>> print(f"{100 * (ratio - 1):.5f}% at {wet * 1e9:.2f} nm")
        0.14994% at 934.46 nm

    References:
        Petters and Kreidenweis (2007), Eq. 6, doi:10.5194/acp-7-1961-2007.
    """
    inputs = []
    for value, inclusive in (
        (kappa, True),
        (dry_diameter, False),
        (kelvin_diameter, False),
    ):
        if np.iscomplexobj(value):
            raise ValueError("Expected real κ, dry diameter and Kelvin length")
        array = np.asarray(value, dtype=np.float64)
        valid = array >= 0 if inclusive else array > 0
        if not np.all(np.isfinite(array) & valid):
            raise ValueError("Require finite κ >= 0, D_dry > 0 and A > 0")
        inputs.append(array)
    k, dry, length = np.broadcast_arrays(*inputs)
    activation_uses(k)
    with np.errstate(over="ignore", under="ignore"):
        log_ratio = np.array(length / dry)
        if not np.all(np.isfinite(log_ratio) & (log_ratio > 0)):
            raise FloatingPointError("Kelvin ratio outside float64 range")
        wet = dry.copy()
        refine = np.zeros_like(k, dtype=bool)
        positive = k > 0
        if np.any(positive):
            log_ratio[positive], growth, refine[positive] = _forward_maximum(
                k[positive], log_ratio[positive]
            )
            wet[positive] *= growth
        ratio = np.array(np.exp(log_ratio))
        # Rounding the log first can change whether the ratio is finite
        # and above one. Resolve values near half an ulp and overflow.
        refine |= np.isclose(
            log_ratio, np.finfo(float).eps / 2, rtol=1e-5, atol=0
        )
        refine |= np.abs(log_ratio - np.log(np.finfo(float).max)) < 1e-10
        refine |= wet >= (1 - 1e-12) * np.finfo(float).max
        # Larger log ratios already imply certain overflow.
        refine &= log_ratio < 710
        for i in np.flatnonzero(refine):
            ratio.flat[i], wet.flat[i] = _precise_maximum(
                k.flat[i], dry.flat[i], length.flat[i]
            )
    if not np.all(np.isfinite(ratio) & (ratio > 1)):
        raise FloatingPointError("Critical ratio must be finite and above one")
    if not np.all(np.isfinite(wet)):
        raise FloatingPointError("Critical wet diameter outside float64 range")
    if dry.ndim == 0:
        return float(ratio), float(wet)
    return ratio, wet
