"""Instantaneous collection reference for small, pure-water CPU samples.

Each distinct physical pair is an alternative first event. In a well-mixed
volume V, its probability in dt is K dt / V to first order for collection
kernel K (Gillespie, 1972, Eqs. 3–4,
https://doi.org/10.1175/1520-0469(1972)029%3C1496:TSCMFC%3E2.0.CO;2).

Here we divide the one-merger inventory change by the box's dry air mass
Md and multiply by the pair rate K / V. The resulting contribution to the
expected specific tendency is the inventory change times K / (V Md).
This quadratic enumeration neither samples nor evolves the box. A supplied
manufactured kernel checks bookkeeping only, without qualifying a closure.
"""

from collections.abc import Callable
from fractions import Fraction
from itertools import combinations
from math import isfinite
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from particula.particles.cloud_moments import project_cloud_moments
from particula.particles.particle_data import ParticleData


class CloudPairTendencies(NamedTuple):
    """Liquid (kg) and number (#) per kg dry air per second, by category."""

    cloud_liquid: float
    cloud_number: float
    rain_liquid: float
    rain_number: float


def _kernel_value(value: float) -> Fraction:
    """Keep the binary64 value exact through weighting and summation."""
    if (
        not isinstance(value, (float, np.float64))
        or not isfinite(value)
        or value < 0
    ):
        raise ValueError("kernel must return a finite nonnegative float64")
    return Fraction(float(value))


def _as_float(value: Fraction) -> float:
    """Reject overflow and loss of a nonzero tendency on final rounding."""
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError("tendency outside float64 range") from error
    if value and result == 0:
        raise ValueError("tendency outside float64 range")
    return result


def cloud_pair_tendencies(
    particles: ParticleData,
    *,
    materials: tuple[tuple[str, float], ...],
    dry_air_mass: NDArray[np.float64],
    liquid_mass_cutoff: float,
    kernel: Callable[[float, float], float],
) -> CloudPairTendencies:
    """Sum initial expected changes over unordered occupied slots.

    The projection validates the initial inventory. Changes are computed
    locally so that unrelated drops cannot obscure small transfers. Compare
    the exact sum of the two binary64 masses with the cutoff before rounding.
    Charge does not enter this mass-only comparison. Inputs are read-only.

    Args:
        particles: One resolved CPU box of volume V (m³) with one water
            lane, unit counts and optionally empty slots.
        materials: Single ("water", density in kg/m³) entry identifying
            the lane as in project_cloud_moments.
        dry_air_mass: Positive float64 array of shape (1,) with Md in kg.
        liquid_mass_cutoff: Positive finite float64 mass (kg). Drops below
            it are cloud and drops at or above it are rain.
        kernel: Pure symmetric function of two drop masses (kg), returning
            finite nonnegative float64 K (m³/s). Both orders are checked
            for each physical pair, including pairs of equal-sized drops.

    Returns:
        (dqc/dt, dNc/dt, dqr/dt, dNr/dt) per kg dry air per second.
        Water is in kg and number is a physical count.

    Raises:
        TypeError: Expected native ParticleData and a callable kernel.
        ValueError: Invalid sample, kernel values or arithmetic range.
    """
    if not callable(kernel):
        raise TypeError("kernel must be callable")
    initial = project_cloud_moments(
        particles,
        water_index=0,
        materials=materials,
        dry_air_mass=dry_air_mass,
        liquid_mass_cutoff=liquid_mass_cutoff,
    )
    if (
        initial.distribution_type != "particle_resolved"
        or particles.n_boxes != 1
        or particles.n_species != 1
    ):
        raise ValueError("expected one resolved box with only water")
    counts = particles.population[0]
    active = counts > 0
    if np.any(counts[active] != 1):
        raise ValueError("each occupied slot must represent one drop")

    masses = particles.masses[0, active, 0].tolist()
    cutoff = Fraction(float(liquid_mass_cutoff))
    scale = Fraction(float(initial.volume[0])) * Fraction(
        float(initial.dry_air_mass[0])
    )
    transfer = cloud_number = rain_number = Fraction(0)
    for left, right in combinations(masses, 2):
        weight = _kernel_value(kernel(left, right))
        if weight != _kernel_value(kernel(right, left)):
            raise ValueError("kernel must be symmetric")
        x, y = Fraction(left), Fraction(right)
        merged = x + y
        # Remove both parents, then add the product. Only water from
        # cloud parents can change category, and only toward rain.
        cloud_parents = [mass for mass in (x, y) if mass < cutoff]
        cloud_change = int(merged < cutoff) - len(cloud_parents)
        cloud_number += weight * cloud_change
        rain_number += weight * (-1 - cloud_change)
        if merged >= cutoff:
            transfer += weight * sum(cloud_parents)

    rain_liquid = _as_float(transfer / scale)
    return CloudPairTendencies(
        -rain_liquid,
        _as_float(cloud_number / scale),
        rain_liquid,
        _as_float(rain_number / scale),
    )
