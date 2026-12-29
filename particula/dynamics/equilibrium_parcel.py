"""Warm ideal-gas ascent in equilibrium with plane liquid water.

Use the constant heat capacity saturation law of Ambaum (2020), Eqs. 13–15,
doi:10.1002/qj.3899. For reversible and pseudoadiabatic limits, enthalpy
and density see Peters et al. (2022), p. 823 and Appendices A–B,
doi:10.1175/JAS-D-21-0118.1. Divide mass fractions by the dry-air fraction
to obtain mixing ratios. Exported liquid no longer contributes to that mass.
"""

from dataclasses import dataclass
from math import ceil, exp, log, log1p
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from particula.util.constants import REF_TEMPERATURE_STP

# Rounded inputs of the hydrostatic balance example, independent of the
# constant-latent-heat closure in the kinetic parcel.
_RD, _RV = 287.05, 461.5  # J/(kg K)
_CPD, _CPV, _CPL = 1005.0, 1850.0, 4186.0  # J/(kg K)
_T0, _T_MAX = REF_TEMPERATURE_STP, 308.15  # K
_L0 = 2_501_000.0  # J/kg at T0
_E0 = 611.2  # Pa at T0
_REFINE_MARGIN = 1e-7  # K around freezing, for integration accuracy only
_ROUND_OFF = 2e-12  # K at the inclusive lower boundary


@dataclass(frozen=True)
class EquilibriumParcel:
    """Warm ascent sampled at the requested pressures, in launch order.

    Attributes:
        pressure: Total pressure (Pa), copied from the input.
        temperature: Parcel temperature (K).
        vapor: Vapor mixing ratio (kg/kg dry air).
        liquid: Suspended liquid (kg/kg dry air).
        exported: Cumulative liquid removed (kg/kg dry air).
        density_temperature: Dry-air temperature at the parcel's pressure
            and bulk density, including suspended liquid loading (K).
        saturation_pressure: Total pressure at first saturation (Pa),
            including between levels, or None if never reached.
    """

    pressure: NDArray[np.float64]
    temperature: NDArray[np.float64]
    vapor: NDArray[np.float64]
    liquid: NDArray[np.float64]
    exported: NDArray[np.float64]
    density_temperature: NDArray[np.float64]
    saturation_pressure: float | None


def _vapor_pressure(temperature: float) -> float:
    """Integrate d ln(es)/dT = L(T)/(Rv T²) from T0, returning Pa."""
    delta = _CPV - _CPL
    return _E0 * exp(
        (
            (_L0 - delta * _T0) * (1 / _T0 - 1 / temperature)
            + delta * log(temperature / _T0)
        )
        / _RV
    )


def _launch_water(
    temperature: float, dew_point: float | None, pressure: float
) -> float:
    """Validate warm, initially liquid-free conditions and return kg/kg."""
    if (
        np.ndim(temperature)
        or np.asarray(temperature).dtype.kind not in "iuf"
        or not _T0 <= float(temperature) <= _T_MAX
    ):
        raise ValueError("temperature must be a scalar in [273.15, 308.15] K")
    if dew_point is None:
        return 0.0
    if (
        np.ndim(dew_point)
        or np.asarray(dew_point).dtype.kind not in "iuf"
        or not _T0 <= float(dew_point) <= float(temperature)
    ):
        raise ValueError("dew_point must lie between 273.15 K and temperature")
    partial = _vapor_pressure(float(dew_point))
    if partial >= pressure:
        raise ValueError("launch vapor pressure must be below total pressure")
    return (_RD / _RV) * partial / (pressure - partial)


def _onset(
    pressure: NDArray[np.float64],
    temperature: float,
    dew_point: float | None,
    exponent: float,
) -> float | None:
    """Find the first crossing along the unsaturated adiabat."""
    if dew_point is None:
        return None
    if float(dew_point) == temperature:
        return float(pressure[0])
    partial = _vapor_pressure(float(dew_point))

    def excess(ratio: float) -> float:
        return partial * ratio - _vapor_pressure(temperature * ratio**exponent)

    # Keep the root independent of sampling, including a last level
    # exactly at an onset returned by a previous call.
    lower = (_T0 / temperature) ** (1 / exponent)
    if excess(lower) < 0:
        return None
    onset = float(pressure[0] * brentq(excess, lower, 1.0, xtol=1e-15))
    return onset if onset >= pressure[-1] else None


def _accumulate(
    value: float, increment: float, correction: float
) -> tuple[float, float]:
    """Use Kahan summation to retain changes smaller than one output ulp."""
    change = increment - correction
    updated = value + change
    return updated, (updated - value) - change


def _saturated_ascent(
    pressure: NDArray[np.float64],
    temperature: NDArray[np.float64],
    vapor: NDArray[np.float64],
    onset: float,
    exponent: float,
    retain: bool,
    max_log_step: float = 0.005,
) -> None:
    """Advance T and vapor together from saturation in log pressure."""
    initial = vapor[0]

    def slope(temp: float, water: float) -> tuple[float, float]:
        # With local export, dH = V dp - h_l dw_out reduces in both
        # limits to C dT + L dw_v = (Rd + w_v Rv) T d ln(p).
        liquid = initial - water if retain else 0.0
        heat = _CPD + _CPV * water + _CPL * liquid
        latent = _L0 + (_CPV - _CPL) * (temp - _T0)
        gas = _RD + _RV * water
        # Differentiate w_v = (Rd/Rv) es/(p-es). Eliminate d ln(es)
        # and divide through by gas/Rd to avoid subtracting es from p.
        denom = heat * (_RD / gas) + water * latent**2 / (_RV * temp**2)
        return (
            (_RD * temp + latent * water) / denom,
            water * (latent * gas / (_RV * temp) - heat) / denom,
        )

    temp = temperature[0] * (onset / pressure[0]) ** exponent
    water = initial
    temp_error = water_error = 0.0
    previous = onset
    for i in np.flatnonzero(pressure < onset):
        # RK4 with a bounded log-pressure step even for sparse output.
        # Preserve pressure changes even between adjacent floating values.
        span = -log1p((previous - pressure[i]) / pressure[i])
        steps = ceil(-span / max_log_step)
        step = span / steps
        for _ in range(steps):
            a, av = slope(temp, water)
            b, bv = slope(temp + step * a / 2, water + step * av / 2)
            c, cv = slope(temp + step * b / 2, water + step * bv / 2)
            d, dv = slope(temp + step * c, water + step * cv)
            temp, temp_error = _accumulate(
                temp, step * (a + 2 * b + 2 * c + d) / 6, temp_error
            )
            water, water_error = _accumulate(
                water, step * (av + 2 * bv + 2 * cv + dv) / 6, water_error
            )
            if temp < _T0 - _REFINE_MARGIN:
                raise ValueError("ascent leaves the warm range below 273.15 K")
        temperature[i], vapor[i] = temp, water
        previous = pressure[i]


def get_equilibrium_parcel(
    pressure: ArrayLike,
    *,
    temperature: float,
    dew_point: float | None,
    liquid: Literal["retain", "remove"],
) -> EquilibriumParcel:
    """Lift one kg of dry air with vapor and initially no liquid.

    Before saturation the vapor mixing ratio is fixed. At saturation,
    condensate either remains suspended (reversible) or leaves immediately
    at the local temperature (pseudoadiabatic). Assume ideal gases, no ice,
    liquid volume, external heating or entrainment. No aerosol is required.
    Saturated ascent uses fourth-order Runge–Kutta steps of at most 0.005
    in log pressure, refined near the freezing limit. Temperatures within
    2e-12 K below 273.15 K are rounded to the boundary.

    Args:
        pressure: Strictly decreasing positive total pressures (Pa), a
            one-dimensional sequence starting at launch with at least two
            levels. The output grid need not resolve saturation.
        temperature: Launch temperature (K), from 273.15 to 308.15.
        dew_point: Launch dew point over liquid (K) in the same range,
            at most the launch temperature. Use None for zero water.
        liquid: "retain" to carry every drop or "remove" for local export.

    Returns:
        EquilibriumParcel with one value per level and the onset pressure.

    Raises:
        ValueError: Invalid levels, launch conditions or liquid choice,
            or the ascent cools below 273.15 K.
    """
    levels = np.asarray(pressure)
    if levels.ndim != 1 or levels.size < 2 or levels.dtype.kind not in "iuf":
        raise ValueError(
            "pressure must be a 1D sequence of at least two real levels"
        )
    levels = levels.astype(np.float64)
    if not np.all(np.isfinite(levels) & (levels > 0)) or np.any(
        np.diff(levels) >= 0
    ):
        raise ValueError(
            "pressure must be finite, positive and strictly decreasing"
        )
    if not isinstance(liquid, str) or liquid not in ("retain", "remove"):
        raise ValueError("liquid must be 'retain' or 'remove'")
    initial = _launch_water(temperature, dew_point, float(levels[0]))
    exponent = (_RD + initial * _RV) / (_CPD + initial * _CPV)
    onset = _onset(levels, float(temperature), dew_point, exponent)
    # Check the endpoint before forming ratios that could underflow.
    # Saturation requires positive dry-air pressure plus at least 611.2 Pa
    # of vapor. On the analytic adiabat leave near-boundary decisions to
    # the final temperature check so inverse rounding cannot reject them.
    if onset is not None:
        outside = levels[-1] <= _E0
    else:
        outside = levels[-1] < float(levels[0]) * (
            (_T0 - _REFINE_MARGIN) / float(temperature)
        ) ** (1 / exponent)
    if outside:
        raise ValueError("ascent leaves the warm range below 273.15 K")
    temp = float(temperature) * (levels / levels[0]) ** exponent
    vapor = np.full_like(levels, initial)
    retain = liquid == "retain"
    if onset is not None:
        _saturated_ascent(levels, temp, vapor, onset, exponent, retain)
        # Near freezing, truncation error on a sparse grid can put a warm
        # endpoint below the cutoff. Refine from onset before deciding.
        if temp[-1] <= _T0 + _REFINE_MARGIN:
            _saturated_ascent(
                levels,
                temp,
                vapor,
                onset,
                exponent,
                retain,
                max_log_step=0.0005,
            )
    if temp[0] == _T0 or temp[-1] < _T0 - _ROUND_OFF:
        raise ValueError("ascent leaves the warm range below 273.15 K")
    np.maximum(temp, _T0, out=temp)
    suspended = initial - vapor if retain else np.zeros_like(vapor)
    exported = np.zeros_like(vapor) if retain else initial - vapor
    density_temp = temp * (1 + vapor * (_RV / _RD)) / (1 + vapor + suspended)
    return EquilibriumParcel(
        levels, temp, vapor, suspended, exported, density_temp, onset
    )
