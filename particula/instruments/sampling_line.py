"""Concentration ratios for a head-on inlet and a straight sampling tube.

Multiply the applicable factors at each particle size before summing over
sizes. This approximation ignores interactions between loss mechanisms.
The tube models assume a uniform entering concentration, a fully developed
parabolic velocity profile and absorbing walls. Check Reynolds number < 2000
separately with the fluid properties and tube geometry. Fit bounds are
inclusive float64 values. Wider inputs are checked before narrowing.

See von der Weiden et al. (2009), doi:10.5194/amt-2-479-2009, pp. 481–484,
Eqs. 2–5, 12, 20 and 24. Diffusion follows Gormley and Kennedy as given
in Fuks (1968 translation), DTIC AD0682062, pp. 81–82, Eqs. 5.2–5.3 and
Table 3.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import betaincc


def _masked(value: ArrayLike) -> bool:
    """Detect missing data before conversion can expose the backing values."""
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, memoryview)
    ):
        return any(_masked(item) for item in value)
    return np.ma.is_masked(value)


def _input(
    value: ArrayLike, name: str, *, allow_zero: bool = False
) -> NDArray[np.floating]:
    """Check each input before broadcasting, including for empty results."""
    if _masked(value):
        raise ValueError(f"{name} must not contain masked values")
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real")
    data = raw.astype(np.result_type(raw.dtype, np.float64), copy=False)
    if not np.all(np.isfinite(data) & (data >= 0 if allow_zero else data > 0)):
        domain = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {domain}")
    return data


def _inlet_inputs(
    stokes_number: ArrayLike,
    wind_speed: ArrayLike,
    tube_speed: ArrayLike,
    fit: str,
    stokes_range: tuple[float, float],
    speed_range: tuple[float, float],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Reject extrapolation of either independent variable of a fit."""
    stokes = _input(stokes_number, "stokes_number")
    wind = _input(wind_speed, "wind_speed")
    speed = _input(tube_speed, "tube_speed")
    with np.errstate(over="ignore", under="ignore"):
        ratio = wind / speed
    low, high = speed_range
    if not np.all((ratio >= low) & (ratio <= high)):
        raise ValueError(
            f"{fit} requires wind_speed/tube_speed in [{low}, {high}]"
        )
    low, high = stokes_range
    if not np.all((stokes >= low) & (stokes <= high)):
        raise ValueError(f"{fit} requires stokes_number in [{low}, {high}]")
    return np.asarray(stokes, dtype=float), np.asarray(ratio, dtype=float)


def get_inlet_aspiration_ratio(
    stokes_number: ArrayLike, wind_speed: ArrayLike, tube_speed: ArrayLike
) -> float | NDArray[np.float64]:
    """Compute the concentration at a thin-walled opening relative to ambient.

    Use a head-on inlet with outer/inner diameter < 1.1. The Belyaev–Levin
    fit (von der Weiden et al., Eq. 5) allows enrichment when the wind
    outruns the suction. The wind/tube speed ratio must be in [0.17, 5.6].

    Args:
        stokes_number: Slip-corrected relaxation time (s) times wind speed
            divided by inner diameter (m), dimensionless, in [0.05, 2.03].
        wind_speed: Positive free-stream speed (m/s).
        tube_speed: Positive mean air speed in the tube (m/s).

    Returns:
        Dimensionless ratio as a float or NumPy broadcast array.

    Raises:
        ValueError: Nonfinite, nonreal, masked, incompatible or out-of-range
            inputs, including any element outside either fit interval.
    """
    stokes, ratio = _inlet_inputs(
        stokes_number,
        wind_speed,
        tube_speed,
        "aspiration",
        (0.05, 2.03),
        (0.17, 5.6),
    )
    inertia = (2 + 0.617 / ratio) * stokes
    result = 1 + (ratio - 1) * inertia / (1 + inertia)
    return float(result) if result.ndim == 0 else result


def get_inlet_entry_ratio(
    stokes_number: ArrayLike, wind_speed: ArrayLike, tube_speed: ArrayLike
) -> float | NDArray[np.float64]:
    """Compute the fraction surviving inertia just inside a head-on inlet.

    Use a thin wall (outer/inner diameter < 1.1) and a wind/tube speed
    ratio in [1, 10]. This Liu et al. fit (von der Weiden et al., Eq. 12)
    excludes aspiration. Below its Stokes range it can exceed unity.
    The lower speed bound is exact. For isokinetic sampling, pass the same
    speed twice to avoid roundoff from a separate flow conversion.

    Args:
        stokes_number: Slip-corrected relaxation time (s) times wind speed
            divided by inner diameter (m), dimensionless, in [0.01, 100].
        wind_speed: Positive free-stream speed (m/s).
        tube_speed: Positive mean air speed in the tube (m/s).

    Returns:
        Dimensionless ratio as a float or NumPy broadcast array.

    Raises:
        ValueError: Nonfinite, nonreal, masked, incompatible or out-of-range
            inputs, including any element outside either fit interval.
    """
    stokes, ratio = _inlet_inputs(
        stokes_number, wind_speed, tube_speed, "entry", (0.01, 100), (1, 10)
    )
    excess = ratio - 1
    result = (1 + excess / (1 + 2.66 * stokes ** (-2 / 3))) / (
        1 + excess / (1 + 0.418 / stokes)
    )
    return float(result) if result.ndim == 0 else result


def _transport_number(
    rate: NDArray[np.floating],
    length: NDArray[np.floating],
    scale: NDArray[np.floating],
    speed: NDArray[np.floating],
    coefficient: float,
) -> NDArray[np.float64]:
    """Form coefficient * rate * length / (scale * speed) without overflow."""
    # Combine exponents separately so even a zero length and a tiny
    # denominator give zero, and large intermediate products can cancel.
    a, i = np.frexp(rate)
    b, j = np.frexp(length)
    c, k = np.frexp(scale)
    d, m = np.frexp(speed)
    with np.errstate(over="ignore", under="ignore"):
        number = np.ldexp(coefficient * a * b / (c * d), i + j - k - m)
        return np.asarray(number, dtype=float)


def get_tube_settling_ratio(
    settling_speed: ArrayLike,
    tube_length: ArrayLike,
    tube_diameter: ArrayLike,
    tube_speed: ArrayLike,
) -> float | NDArray[np.float64]:
    """Compute settling penetration in a horizontal round laminar tube.

    Check Re < 2000 before use. For fall number ε = 3wL/(4dU) at or
    above one, no particles survive (von der Weiden et al., Eq. 24).

    Args:
        settling_speed: Nonnegative downward terminal speed w (m/s).
        tube_length: Nonnegative horizontal length L (m).
        tube_diameter: Positive inner diameter d (m).
        tube_speed: Positive mean air speed U (m/s).

    Returns:
        Dimensionless outlet/inlet ratio as a float or NumPy broadcast array.

    Raises:
        ValueError: Nonfinite, nonreal, masked, incompatible or out-of-range
            inputs.
    """
    fall = _transport_number(
        _input(settling_speed, "settling_speed", allow_zero=True),
        _input(tube_length, "tube_length", allow_zero=True),
        _input(tube_diameter, "tube_diameter"),
        _input(tube_speed, "tube_speed"),
        0.75,
    )
    # Integrating the surviving chords gives (16/3π) ∫ε¹ sqrt(1-t^(2/3)) dt.
    # Substitute x=t^(2/3) to avoid subtracting near-equals at full loss.
    result = betaincc(1.5, 1.5, np.minimum(fall, 1) ** (2 / 3))
    return float(result) if result.ndim == 0 else result


def get_tube_diffusion_ratio(
    diffusivity: ArrayLike, tube_length: ArrayLike, volumetric_flow: ArrayLike
) -> float | NDArray[np.float64]:
    """Compute diffusion penetration in a round laminar tube (Re < 2000).

    Use the full undisturbed length once. Splitting it would reset the
    radial distribution. At fixed actual flow the diameter cancels.
    The two Gormley–Kennedy approximations switch at ξ = πDL/Q = 0.02,
    with a downward step of about 0.0028.

    Args:
        diffusivity: Nonnegative particle diffusion coefficient D (m²/s).
        tube_length: Nonnegative length L (m).
        volumetric_flow: Positive actual volume flow Q (m³/s).

    Returns:
        Dimensionless outlet/inlet ratio as a float or NumPy broadcast array.

    Raises:
        ValueError: Nonfinite, nonreal, masked, incompatible or out-of-range
            inputs.
    """
    xi = _transport_number(
        _input(diffusivity, "diffusivity", allow_zero=True),
        _input(tube_length, "tube_length", allow_zero=True),
        _input(volumetric_flow, "volumetric_flow"),
        np.asarray(1.0),
        np.pi,
    )
    # Bound the unused branches. Beyond ξ=210 even the slowest exponential
    # rounds to zero in float64. Table 3 supports 57, printed as 5.7 in 5.2.
    small = np.minimum(xi, 0.02)
    large = np.minimum(xi, 210)
    with np.errstate(under="ignore"):
        short = (
            1 - 2.56 * small ** (2 / 3) + 1.2 * small + 0.177 * small ** (4 / 3)
        )
        long = (
            0.819 * np.exp(-3.657 * large)
            + 0.097 * np.exp(-22.3 * large)
            + 0.032 * np.exp(-57 * large)
        )
    result = np.where(xi < 0.02, short, long)
    return float(result) if result.ndim == 0 else result
