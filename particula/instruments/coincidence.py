"""Coincidence of independent arrivals at an extending particle counter.

Each arrival restarts the dead time, even if the counter misses it. For the
Poisson model and Lambert W inversion see Collins, Dick and Romay (2013),
Aerosol Science and Technology 47, 177–182, doi:10.1080/02786826.2012.737049.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import lambertw


def _counter_inputs(
    rate: ArrayLike, pulse_time: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate each input before broadcasting, even for empty outputs."""
    if np.iscomplexobj(rate) or np.iscomplexobj(pulse_time):
        raise ValueError("count rate and pulse_time must be real")
    counts = np.asarray(rate, dtype=float)
    duration = np.asarray(pulse_time, dtype=float)
    if not np.all(np.isfinite(counts) & (counts >= 0)):
        raise ValueError("count rate must be finite and nonnegative")
    if not np.all(np.isfinite(duration) & (duration > 0)):
        raise ValueError("pulse_time must be finite and positive")
    return counts, duration


def get_coincidence_recorded_rate(
    true_rate: ArrayLike, pulse_time: ArrayLike
) -> float | NDArray[np.float64]:
    """Predict the raw pulse rate of an extending (paralyzable) counter.

    For independent Poisson arrivals at a steady rate λ, a pulse is recorded
    only after a gap of at least t seconds. The mean rate λ exp(−λt) falls
    again above λ = 1/t. An instrument using live-time correction already
    reports a corrected concentration. Do not correct it a second time.

    Args:
        true_rate: Finite nonnegative arrival rate (s⁻¹) before coincidence,
            e.g. one detector's expected rate from get_counter_response.
        pulse_time: Finite positive effective dead time t (s) for the chosen
            pulse threshold. Must broadcast with true_rate.

    Returns:
        Expected recorded rate (s⁻¹) as a scalar or broadcast array.

    Raises:
        ValueError: Inputs are complex, outside their domains or incompatible
            for broadcasting.
    """
    rate, duration = _counter_inputs(true_rate, pulse_time)
    with np.errstate(over="ignore", under="ignore"):
        occupancy = rate * duration
        # Apply the attenuation in halves so the exponential cannot
        # underflow to zero while the recorded rate is still representable.
        attenuation = np.exp(-0.5 * occupancy)
        recorded = rate * attenuation * attenuation
        # At the maximum, independent rounding of the two factors can
        # otherwise put a forward result outside the inverse domain.
        peak = (1 / np.e) / duration
        result = np.where(
            rate == 1 / duration, peak, np.minimum(recorded, peak)
        )
    return float(result) if result.ndim == 0 else result


def get_coincidence_corrected_rate(
    recorded_rate: ArrayLike, pulse_time: ArrayLike
) -> float | NDArray[np.float64]:
    """Recover the lower true rate for an extending (paralyzable) counter.

    Assume independent Poisson arrivals at a steady rate λ with λt ≤ 1.
    For a positive recorded rate m below 1/(et), two true rates are possible.
    The principal Lambert W solution −W₀(−mt)/t selects the smaller one.
    At the peak the unique solution is 1/t. Above it no solution exists.
    An instrument using live-time correction already reports a corrected
    concentration. Do not apply this correction to it.

    Args:
        recorded_rate: Finite nonnegative raw pulse rate m (s⁻¹).
        pulse_time: Finite positive effective dead time t (s) for the chosen
            pulse threshold. Must broadcast with recorded_rate.

    Returns:
        True rate (s⁻¹) on the rising branch as a scalar or broadcast array.

    Raises:
        ValueError: Inputs are complex, outside their domains or incompatible
            for broadcasting, a rate exceeds the peak, or the corrected
            rate exceeds the floating-point range.
    """
    rate, duration = _counter_inputs(recorded_rate, pulse_time)
    with np.errstate(over="ignore", under="ignore"):
        peak = (1 / np.e) / duration
        if np.any(rate > peak):
            raise ValueError(
                "Recorded rate exceeds the two-solution limit 1/(e * "
                "pulse_time). No true rate exists above this peak."
            )
        # SciPy can return NaN at -1/e. Handle the peak analytically and
        # keep sub-peak products strictly inside the real branch.
        product = np.minimum(rate * duration, np.nextafter(1 / np.e, 0))
        # m exp(−W₀(−mt)) also preserves m when mt underflows to zero.
        corrected = rate * np.exp(-lambertw(-product).real)
        result = np.where(rate == peak, 1 / duration, corrected)
    if not np.all(np.isfinite(result)):
        raise ValueError("corrected rate exceeds the floating-point range")
    return float(result) if result.ndim == 0 else result
