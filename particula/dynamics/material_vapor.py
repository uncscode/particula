"""Reversible exchange of a vapor with a material in a well-mixed box.

For the linear model in https://github.com/uncscode/particula/issues/2387,
the net flux to the material is F = v A C - b M (kg/s). With dC/dt = -F/V
and dM/dt = F, the total mass V C + M is constant during exchange. The gas
and material masses relax toward shares b/(k+b) and k/(k+b) of that total,
respectively, where k = v A / V.
"""

from math import exp, expm1, frexp, isfinite, ldexp
from sys import float_info

import numpy as np


def _nonnegative(value: float, name: str) -> float:
    """Convert a finite, nonnegative real scalar to double precision."""
    if isinstance(value, (bool, np.timedelta64)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real scalar.")
    try:
        scalar = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} exceeds float range.") from error
    if not isfinite(scalar) or scalar < 0 or (scalar == 0 and value != 0):
        raise ValueError(f"{name} must be finite and nonnegative.")
    return scalar


def _product(*factors: float, divisor: float = 1.0) -> float:
    """Scale by powers of two so only the final product can under/overflow."""
    denominator, power = frexp(divisor)
    mantissa, exponent = 1.0, -power
    for factor in factors:
        fraction, power = frexp(factor)
        mantissa *= fraction
        exponent += power
    try:
        return ldexp(mantissa / denominator, exponent)
    except OverflowError as error:
        raise ValueError("Exchange exceeds float range.") from error


def get_material_vapor_exchange_step(
    concentration: float,
    material_mass: float,
    *,
    volume: float,
    area: float,
    uptake_velocity: float,
    return_coefficient: float,
    time_step: float,
) -> tuple[float, float]:
    """Exchange one vapor with a material at fixed volume and constant rates.

    Pass the selected gas column's scalar value and retain the returned
    material mass separately between calls. This exact exchange step neither
    mutates the aerosol nor applies ventilation. All inputs must be finite
    nonnegative real scalars, with strictly positive volume.

    Args:
        concentration: Vapor concentration C in kg/m³ of air.
        material_mass: Stored vapor mass M in kg.
        volume: Air volume V in m³.
        area: Exposed material area A in m².
        uptake_velocity: Uptake velocity v in m/s.
        return_coefficient: First-order release coefficient b in s⁻¹.
        time_step: Elapsed time in seconds.

    Returns:
        Updated vapor concentration (kg/m³) and stored mass (kg).

    Raises:
        TypeError: An input is boolean, nonnumeric, complex or nonscalar.
        ValueError: An input is outside its domain or a rate or result
            exceeds floating-point range.
    """
    concentration = _nonnegative(concentration, "concentration")
    material_mass = _nonnegative(material_mass, "material_mass")
    volume = _nonnegative(volume, "volume")
    area = _nonnegative(area, "area")
    uptake_velocity = _nonnegative(uptake_velocity, "uptake_velocity")
    release = _nonnegative(return_coefficient, "return_coefficient")
    time_step = _nonnegative(time_step, "time_step")
    if volume == 0:
        raise ValueError("volume must be positive.")
    if time_step == 0:
        return concentration, material_mass

    uptake = _product(uptake_velocity, area, divisor=volume)
    if uptake == 0 and uptake_velocity > 0 and area > 0:
        raise ValueError("Uptake rate is below float range.")
    rate = uptake + release
    if not isfinite(rate):
        raise ValueError("Combined exchange rate must be finite.")
    if rate == 0:
        return concentration, material_mass

    # Evaluate both shares directly. Subtracting uptake from the original
    # gas would erase a small surviving vapor concentration after a long step.
    depth = rate * time_step
    # Applying the decay in halves keeps a representable remainder even
    # when exp(-depth) alone would underflow.
    half_decay = exp(-0.5 * depth)
    # Integral of exp(-rate * t), including the limit for tiny steps.
    duration = (
        time_step if depth < float_info.epsilon else -expm1(-depth) / rate
    )
    new_concentration = concentration * half_decay * half_decay
    new_concentration += _product(release, duration, concentration)
    new_concentration += _product(
        release, duration, material_mass, divisor=volume
    )
    new_mass = material_mass * half_decay * half_decay
    new_mass += _product(uptake, duration, material_mass)
    new_mass += _product(uptake, duration, concentration, volume)
    if not isfinite(new_concentration) or not isfinite(new_mass):
        raise ValueError("Exchange must give finite concentration and mass.")
    return new_concentration, new_mass
