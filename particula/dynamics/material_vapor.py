"""Reversible exchange of a vapor with a material in a well-mixed box.

For the linear exchange law in Alfarra et al. (2023), Eq. 2.4.2
(https://doi.org/10.1007/978-3-031-22277-1_2), expressed in kg and seconds,
the net flux to the material is F = v A C - b M (kg/s). With dC/dt = -F/V
and dM/dt = F, the total mass V C + M is constant during exchange. The gas
and material masses relax toward shares b/(k+b) and k/(k+b) of that total,
respectively, where k = v A / V.
"""

from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from math import isfinite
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

    Pass one box's scalar value for the selected vapor and retain the returned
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
        ValueError: An input is outside its domain, a rate or result exceeds
            float range, or rounding the outputs would violate mass balance
            by more than two double-precision epsilons relative to total mass.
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

    # A tiny rate can transfer a measurable mass in a large volume. Keep
    # the wider exponent range through the sum of both contributions, then
    # round each inventory once. Isolate precision from the caller's context.
    context = Context(
        prec=40,
        rounding=ROUND_HALF_EVEN,
        Emin=-999999,
        Emax=999999,
        clamp=0,
        traps=[],
    )
    with localcontext(context):
        air = Decimal(volume)
        uptake = Decimal(uptake_velocity) * Decimal(area) / air
        rate = uptake + Decimal(release)
        if rate == 0:
            return concentration, material_mass
        if not isfinite(float(rate)) or (uptake and float(uptake) == 0):
            raise ValueError("Exchange rate is outside float range.")

        depth = rate * Decimal(time_step)
        remaining = (-depth).exp()
        # Below this depth the linear term has relative error < 5e-21
        # and avoids cancellation in 1 - exp(-depth).
        relaxed = depth if depth < Decimal("1e-20") else 1 - remaining
        total = air * Decimal(concentration) + Decimal(material_mass)
        # Nonnegative shares preserve a small surviving concentration
        # that subtraction of the net flux could cancel.
        new_concentration = float(
            remaining * Decimal(concentration)
            + relaxed * total * Decimal(release) / (rate * air)
        )
        new_mass = float(
            remaining * Decimal(material_mass) + relaxed * total * uptake / rate
        )
        if not isfinite(new_concentration) or not isfinite(new_mass):
            raise ValueError(
                "Exchange must give finite concentration and mass."
            )
        # Two individually rounded subnormal outputs can even double the
        # initial inventory. Check in kg before handing them to the caller.
        rounded = air * Decimal(new_concentration) + Decimal(new_mass)
        if abs(rounded - total) > total * Decimal(2 * float_info.epsilon):
            raise ValueError("Float rounding would violate mass balance.")
    return new_concentration, new_mass
