"""Provisional pure-liquid boxes and initial collection rates on NumPy CPU.

See comparison_inputs.md for the spectra, finite-volume correction and limits.
Seifert and Beheng (2001), doi:10.1016/S0169-8095(01)00126-0, Eq. (4)
supplies the pair kernel. Appendix A gives a separately corrected closure.
Kessler uses the continuous limit documented in dynamics/bulk/kessler.py.
"""

from math import fsum
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from particula.dynamics import sb2001
from particula.dynamics.bulk.kessler import get_kessler_collection_rates
from particula.dynamics.coagulation.particle_resolved_step import (
    _cloud_pair_reference as pairs,
)
from particula.particles.cloud_moments import (
    CloudMoments,
    project_cloud_moments,
)
from particula.particles.particle_data import ParticleData
from particula.util.constants import GAS_CONSTANT, MOLECULAR_WEIGHT_AIR

CUTOFF = sb2001.THRESHOLD_MASS  # kg
WATER_DENSITY = 1000.0  # kg/m³
MATERIALS = (("water", WATER_DENSITY),)
VOLUME = 2.0**-19  # m³
DRY_DENSITY = 1.125  # kg/m³
TEMPERATURE = 285.0  # K
PRESSURE = DRY_DENSITY * GAS_CONSTANT * TEMPERATURE / MOLECULAR_WEIGHT_AIR  # Pa
NU = 0.0  # fixed cloud mass exponent, including for A and B
_UNIT = 2.0**-40  # kg


class InitialRates(NamedTuple):
    """Projection and specific rates per kg dry air per second.

    Both pair vectors and each SB2001 contribution use (qc, Nc, qr, Nr)
    order with kg of water and physical counts. Kessler supplies positive
    mass transfers (conversion, accretion) only.
    """

    projection: CloudMoments
    distinct: pairs.CloudPairTendencies
    mean_field: pairs.CloudPairTendencies
    bulk: sb2001.CollectionRates
    kessler: tuple[float, float]


def _cloud_masses(case: str) -> NDArray[np.float64]:
    """Return 128 cloud masses in kg, one per physical drop."""
    if case in ("A", "rainy"):
        return np.repeat([31, 33], 64) * _UNIT
    if case == "B":
        return np.repeat([24, 280], [124, 4]) * _UNIT
    if case == "C":
        # NU = 0. Integrate y exp(-y) over equal probability cells.
        # Work back from the small upper tail in survival s = exp(-y).
        # Factor the difference of s (1 - log s) at the two edges
        # to avoid subtracting nearly equal first moments.
        mean = 32 * _UNIT
        tail = np.exp(-CUTOFF / mean)
        step = (1 - tail) / 128
        right = tail + np.arange(127, -1, -1) * step
        width = np.log1p(step / right)
        return mean * (-np.log(right + step) + (1 - width * (right / step)))
    raise ValueError("Expected A, B, C or rainy")


def sample(case: str, *, copies: int = 1) -> ParticleData:
    """Build a fresh box with unit counts or a scaled discrete inventory.

    Args:
        case: A (narrow), B (upper tail), C (truncated gamma in mass)
            or rainy (A plus two drops at twice the cutoff).
        copies: Integer replication factor. One gives resolved slots.
            Larger factors multiply counts and air volume together and
            group equal masses into discrete bins without expanding them.
            Dry air mass in kg is always DRY_DENSITY times sample volume.

    Returns:
        One pure-water box, masses in kg and volume in m³.

    Raises:
        ValueError: Unknown case, nonpositive or non-Python integer factor
            or total count above the consecutive integer range of float64.
    """
    masses = _cloud_masses(case)
    if case == "rainy":
        masses = np.append(masses, [2 * CUTOFF, 2 * CUTOFF])
    if type(copies) is not int or not 1 <= copies <= 2**53 // masses.size:
        raise ValueError("Require positive integer copies and <= 2**53 drops")
    if copies == 1:
        counts = np.ones_like(masses)
    else:
        masses, frequency = np.unique(masses, return_counts=True)
        counts = (frequency * copies).astype(np.float64)
    return ParticleData(
        masses=masses[None, :, None],
        population=counts[None, :],
        charge=np.zeros((1, masses.size)),
        density=np.array([WATER_DENSITY]),
        volume=np.array([VOLUME * copies]),
        distribution_type="particle_resolved" if copies == 1 else "discrete",
    )


def _mean_field(
    masses: NDArray[np.float64], distinct: pairs.CloudPairTendencies
) -> pairs.CloudPairTendencies:
    """Add half a diagonal merger per unit slot in the base box."""
    transfer, cloud_loss, rain_gain = [], [], []
    for x in masses.tolist():
        rate = sb2001.collection_kernel(x, x) / (2 * VOLUME**2 * DRY_DENSITY)
        if x >= CUTOFF:
            rain_gain.append(-rate)
        elif 2 * x >= CUTOFF:
            transfer.append(2 * x * rate)
            cloud_loss.append(2 * rate)
            rain_gain.append(rate)
        else:
            cloud_loss.append(rate)
    water = distinct.rain_liquid + fsum(transfer)
    return pairs.CloudPairTendencies(
        -water,
        distinct.cloud_number - fsum(cloud_loss),
        water,
        distinct.rain_number + fsum(rain_gain),
    )


def initial_rates(case: str) -> InitialRates:
    """Evaluate the four initial calculations on the same unit-count box.

    Args:
        case: Any case accepted by sample.

    Returns:
        Projected moments and instantaneous rates. The mean field is
        for the discrete empirical spectrum, including its diagonal.

    Raises:
        ValueError: Unknown case or inadmissible projection or rates.
    """
    drops = sample(case)
    dry_mass = DRY_DENSITY * drops.volume
    projection = project_cloud_moments(
        drops,
        materials=MATERIALS,
        water_index=0,
        dry_air_mass=dry_mass,
        liquid_mass_cutoff=CUTOFF,
    )
    distinct = pairs.cloud_pair_tendencies(
        drops,
        materials=MATERIALS,
        dry_air_mass=dry_mass,
        liquid_mass_cutoff=CUTOFF,
        kernel=sb2001.collection_kernel,
    )
    fields = projection.values
    qc, qr = fields["mass", "cloud"], fields["mass", "rain"]
    bulk = sb2001.collection_rates(
        qc=qc[0],
        nc=fields["number", "cloud"][0],
        qr=qr[0],
        nr=fields["number", "rain"][0],
        dry_air_density=DRY_DENSITY,
        nu=NU,
    )
    conversion, accretion = get_kessler_collection_rates(qc, qr)
    return InitialRates(
        projection,
        distinct,
        _mean_field(drops.masses[0, :, 0], distinct),
        bulk,
        (float(conversion[0]), float(accretion[0])),
    )
