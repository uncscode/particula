"""Effective molecular pair coefficients for the synthetic dry box only."""

from math import exp, isfinite, log10
from typing import NamedTuple

# (titration direction, high-loss power, association direction)
STRESSES = {
    "central": (0, 0, 0),
    "slow": (-1, 0, 0),
    "fast": (1, 0, 0),
    "loss1-": (0, 1, -1),
    "loss1+": (0, 1, 1),
    "loss2-": (0, 2, -1),
    "loss2+": (0, 2, 1),
}


class Rates(NamedTuple):
    """JPL effective coefficients in cm³ molecule⁻¹ s⁻¹, including M."""

    stabilization: float
    titration: float
    ozone_loss: float
    return_no: float
    abstraction: float
    association: float
    thermal: float


def falloff(low_m, high):
    """Apply JPL 25-1 Eq. 2.3 to k0[M] and k∞ in the same pair units."""
    if not (isfinite(low_m) and low_m >= 0 and isfinite(high) and high > 0):
        raise ValueError("invalid falloff inputs")
    if low_m == 0:
        return 0.0
    ratio = low_m / high
    return low_m / (1 + ratio) * 0.6 ** (1 / (1 + log10(ratio) ** 2))


def coefficients(temperature, density, stress="central"):
    """Evaluate both K1 branches at T (K) and current M (molecules/cm³)."""
    if not (265 <= temperature <= 298 and isfinite(density) and density >= 0):
        raise ValueError("outside synthetic rate domain")
    if stress not in STRESSES:
        raise ValueError("unknown stress")
    titration, power, sign = STRESSES[stress]
    ratio = 298 / temperature

    def factor(f, g):
        return f * exp(g * abs(1 / temperature - 1 / 298))

    high = 2.3e-11 * ratio**0.2
    association = falloff(3.4e-31 * ratio**1.6 * density, high)
    association *= factor(1.35, 100) ** (sign * power)
    if not 0 <= association < high:
        raise ValueError("K1 association outside physical coefficient domain")
    intercept = 5.3e-12 * exp(200 / temperature) * factor(1.06, 80) ** power
    rates = Rates(
        6.1e-34 * ratio**2.4 * density / factor(1.10, 50) ** power,
        3e-12 * exp(-1500 / temperature) * factor(1.07, 130) ** titration,
        8e-12 * exp(-2060 / temperature),
        falloff(9.1e-32 * ratio**1.5 * density, 3e-11),
        intercept * (1 - association / high),
        association,
        1.2e-13 * exp(-2450 / temperature),
    )
    if not all(isfinite(k) and k >= 0 for k in rates):
        raise ValueError("invalid molecular coefficient")
    return rates
