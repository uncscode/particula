"""Observe cloud and rain in a native CPU particle sample.

For each category, sum represented counts and count times liquid mass,
then divide both sums by the box's dry air mass. Multiply these specific
quantities by dry air mass divided by volume to recover number and liquid
mass per cubic metre. Dry cores contribute to neither classification nor
liquid mass. This diagnostic does not infer activation or evolve particles.

Reductions use float64. If a positive product or normalized inventory falls
below the normal range, that field and box are recomputed from the binary
inputs as exact fractions, rounding only after division by dry air mass.
This preserves representable subnormals and lets tiny contributions combine.
If independent reductions put rain water below the cutoff times rain
number, both rain fields in that box use the same exact reduction.
Overflow, invalid arithmetic and positive inventories that would round to
zero raise ValueError. No lower cutoff is applied to the population.

Examples:
    >>> import numpy as np
    >>> from particula.particles.particle_data import ParticleData
    >>> from particula.particles.cloud_moments import project_cloud_moments
    >>> drops = ParticleData(
    ...     masses=np.array([[[5e-13], [1e-12]]]),
    ...     population=np.array([[3.0, 2.0]]),
    ...     charge=np.zeros((1, 2)),
    ...     density=np.array([1000.0]),
    ...     volume=np.array([1.5]),
    ...     distribution_type="discrete",
    ... )
    >>> observed = project_cloud_moments(
    ...     drops, water_index=0, materials=(("water", 1000.0),),
    ...     dry_air_mass=np.array([2.0]), liquid_mass_cutoff=1e-12,
    ... )
    >>> observed.values["number", "cloud"]
    array([1.5])
    >>> observed.values["number", "rain"]
    array([1.])
"""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from particula.particles.particle_data import ParticleData

_FloatArray = NDArray[np.float64]
_Field = tuple[str, str]
_Materials = tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class CloudMoments:
    """Detached particle projection with one float64 value per box.

    Attributes:
        values: Liquid mass and represented number per kg dry air for
            cloud and rain. All four keys are present even for empty boxes.
            Missing keys denote unavailable quantities.
        units: Units by field key, relative to dry air.
        origin: Provenance shared by all four observed fields.
        distribution_type: Native count representation.
        volume: Represented air volume (m³).
        dry_air_mass: Represented dry air mass (kg).
        materials: Ordered (name, density in kg/m³) pairs, including water.
        water_index: Zero-based liquid lane.
        liquid_mass_cutoff: Single-drop liquid mass threshold (kg).
        equality_category: Category at the threshold.
        eligibility: Whether all active pure drops or a caller mask was used.
        dry_mass: Selected dry cores by name (kg/kg dry air).
        excluded_number: Unselected number (#/kg dry air).
        excluded_water: Unselected liquid (kg/kg dry air).
        excluded_dry_mass: Unselected dry material by name (kg/kg dry air).
    """

    values: Mapping[_Field, _FloatArray]
    distribution_type: str
    volume: _FloatArray
    dry_air_mass: _FloatArray
    materials: _Materials
    water_index: int
    liquid_mass_cutoff: float
    eligibility: str
    dry_mass: Mapping[str, _FloatArray]
    excluded_number: _FloatArray
    excluded_water: _FloatArray
    excluded_dry_mass: Mapping[str, _FloatArray]

    origin: ClassVar[str] = "projected_from_particles"
    equality_category: ClassVar[str] = "rain"
    units: ClassVar[Mapping[_Field, str]] = MappingProxyType(
        {
            ("mass", "cloud"): "kg/kg",
            ("mass", "rain"): "kg/kg",
            ("number", "cloud"): "#/kg",
            ("number", "rain"): "#/kg",
        }
    )


def _validate_materials(
    particles: ParticleData, materials: _Materials, water_index: int
) -> None:
    """Check the caller's lane assignment against the native density vector."""
    if (
        not isinstance(materials, tuple)
        or len(materials) != particles.n_species
    ):
        raise ValueError("supply a tuple with one entry per material lane")
    names: set[str] = set()
    for lane, pair in enumerate(materials):
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError("each material must be a (name, density) pair")
        name, density = pair
        if (
            not isinstance(name, str)
            or not name
            or name != name.strip()
            or name in names
        ):
            raise ValueError("material names must be unique and nonblank")
        names.add(name)
        if (
            not isinstance(density, (int, float, np.integer, np.floating))
            or isinstance(density, bool)
            or density != particles.density[lane]
        ):
            raise ValueError("material density must match each native lane")
    if (
        isinstance(water_index, bool)
        or not isinstance(water_index, (int, np.integer))
        or not 0 <= water_index < len(materials)
        or materials[water_index][0] != "water"
    ):
        raise ValueError("water_index must identify the 'water' lane")


def _select_drops(
    particles: ParticleData,
    water_index: int,
    eligible: NDArray[np.bool_] | None,
) -> NDArray[np.bool_]:
    """Validate occupancy independently of the caller's activation choice."""
    active = particles.population > 0
    material = np.any(particles.masses > 0, axis=2)
    if np.any(active & ~material):
        raise ValueError("active particles must contain material")
    if particles.distribution_type == "particle_resolved" and np.any(
        ~active & (material | (particles.charge != 0))
    ):
        raise ValueError("free resolved slots must have zero mass and charge")
    if eligible is None:
        if any(
            np.any(active & (particles.masses[:, :, lane] > 0))
            for lane in range(particles.n_species)
            if lane != water_index
        ):
            raise ValueError("supply eligible for samples with dry material")
        return active
    if (
        not isinstance(eligible, np.ndarray)
        or eligible.dtype != np.bool_
        or eligible.shape != active.shape
    ):
        raise ValueError("eligible must be a boolean array matching population")
    selected = active & eligible
    if np.any(selected & (particles.masses[:, :, water_index] == 0)):
        raise ValueError("eligible particles must have positive liquid mass")
    return selected


def _specific_inventory(
    count: _FloatArray,
    mask: NDArray[np.bool_],
    dry_air_mass: _FloatArray,
    mass: _FloatArray | None = None,
) -> _FloatArray:
    """Recover underflowed products before rounding a per-box inventory."""
    tiny = np.finfo(np.float64).tiny
    amount = count if mass is None else count * mass
    total = np.sum(amount, axis=1, where=mask)
    result = total / dry_air_mass
    retry = (total > 0) & (result < tiny)
    if mass is not None:
        # Include products rounded all the way to zero. They can become
        # significant after summation or division by a small dry air mass.
        retry |= np.any(
            mask & (count > 0) & (mass > 0) & (amount < tiny), axis=1
        )
    _recompute_inventory(result, retry, count, mask, dry_air_mass, mass)
    return result


def _recompute_inventory(
    result: _FloatArray,
    retry: NDArray[np.bool_],
    count: _FloatArray,
    mask: NDArray[np.bool_],
    dry_air_mass: _FloatArray,
    mass: _FloatArray | None = None,
) -> None:
    """Replace flagged box totals with one rounding after normalization."""
    for box in np.flatnonzero(retry):
        exact = Fraction(0)
        for slot in np.flatnonzero(mask[box] & (count[box] > 0)):
            term = Fraction(float(count[box, slot]))
            if mass is not None:
                term *= Fraction(float(mass[box, slot]))
            exact += term
        result[box] = float(exact / Fraction(float(dry_air_mass[box])))
        if result[box] == 0:
            raise ValueError("positive inventory outside float64 range")


def _rain_inventories(
    count: _FloatArray,
    rain: NDArray[np.bool_],
    dry_air_mass: _FloatArray,
    water: _FloatArray,
    cutoff: float,
) -> tuple[_FloatArray, _FloatArray]:
    """Recover both rain moments if masked sums violate the mass bound."""
    mass = _specific_inventory(count, rain, dry_air_mass, water)
    number = _specific_inventory(count, rain, dry_air_mass)
    # Overflow of this diagnostic product also calls for a retry, even
    # when both actual inventories are finite. A zero bound is harmless.
    with np.errstate(over="ignore", under="ignore"):
        retry = mass < cutoff * number
    if np.any(retry):
        _recompute_inventory(mass, retry, count, rain, dry_air_mass, water)
        _recompute_inventory(number, retry, count, rain, dry_air_mass)
    return mass, number


def project_cloud_moments(
    particles: ParticleData,
    *,
    water_index: int,
    materials: _Materials,
    dry_air_mass: _FloatArray,
    liquid_mass_cutoff: float,
    eligible: NDArray[np.bool_] | None = None,
) -> CloudMoments:
    """Reduce a count distribution without modifying inputs or sampling.

    Supply complete NumPy arrays. Masked values cannot establish a closed
    inventory. The returned arrays are writable copies with fixed field keys.
    If the reduced rain moments suggest a mean below the cutoff, recompute
    both from the selected inputs, rounding each only after division by dry
    mass. The two final roundings can still differ at the category boundary.

    Args:
        particles: Discrete bins or particle-resolved slots with raw counts
            of shape (boxes, slots) and masses in kg per particle.
        water_index: Zero-based index of the lane named "water".
        materials: Tuple of unique (name, density in kg/m³) pairs in native
            order. The caller identifies materials of equal density.
        dry_air_mass: Positive finite float64 array of shape (boxes,) in kg
            for the same samples as the native volumes.
        liquid_mass_cutoff: Positive finite float64 threshold in kg per
            drop. Liquid below this value is cloud. Equality goes to rain.
        eligible: Boolean array matching population. True selects activated
            drops with positive liquid. Empty slots and bins are ignored.
            Required for any occupied dry material, including wet cores.
            Defaults to all occupied drops for pure water.

    Returns:
        Detached per-box moments and inventories per kg dry air.

    Raises:
        TypeError: The input is not native CPU ParticleData.
        ValueError: Unsupported representation, invalid storage, material
            binding, geometry, cutoff, selection or arithmetic range.
    """
    if not isinstance(particles, ParticleData):
        raise TypeError("expected native CPU ParticleData")
    kind = particles.distribution_type
    if not isinstance(kind, str) or kind not in (
        "particle_resolved",
        "discrete",
    ):
        raise ValueError("expected particle_resolved or discrete counts")
    arrays = (
        particles.population,
        particles.masses,
        particles.charge,
        particles.volume,
        particles.density,
        dry_air_mass,
        eligible,
    )
    if any(isinstance(a, (np.ma.MaskedArray, np.matrix)) for a in arrays):
        raise ValueError("masked arrays and matrix inputs are unsupported")
    particles.validate_representation()
    _validate_materials(particles, materials, water_index)
    if (
        not isinstance(dry_air_mass, np.ndarray)
        or dry_air_mass.shape != particles.volume.shape
        or dry_air_mass.dtype != np.float64
        or not np.all(np.isfinite(dry_air_mass) & (dry_air_mass > 0))
    ):
        raise ValueError("dry_air_mass must be positive finite float64 per box")
    if (
        not isinstance(liquid_mass_cutoff, (float, np.float64))
        or not np.isfinite(liquid_mass_cutoff)
        or liquid_mass_cutoff <= 0
    ):
        raise ValueError("liquid_mass_cutoff must be positive finite float64")

    selected = _select_drops(particles, water_index, eligible)
    water = particles.masses[:, :, water_index]
    cloud = selected & (water < liquid_mass_cutoff)
    rain = selected & (water >= liquid_mass_cutoff)
    excluded = ~selected
    count = particles.population

    def specific(
        mask: NDArray[np.bool_], mass: _FloatArray | None = None
    ) -> _FloatArray:
        return _specific_inventory(count, mask, dry_air_mass, mass)

    try:
        with np.errstate(under="ignore", over="raise", invalid="raise"):
            rain_mass, rain_number = _rain_inventories(
                count, rain, dry_air_mass, water, liquid_mass_cutoff
            )
            values = {
                ("mass", "cloud"): specific(cloud, water),
                ("mass", "rain"): rain_mass,
                ("number", "cloud"): specific(cloud),
                ("number", "rain"): rain_number,
            }
            dry_mass = {}
            excluded_dry = {}
            for lane, (name, _) in enumerate(materials):
                if lane != water_index:
                    mass = particles.masses[:, :, lane]
                    dry_mass[name] = specific(selected, mass)
                    excluded_dry[name] = specific(excluded, mass)
            excluded_number = specific(excluded)
            excluded_water = specific(excluded, water)
    except (FloatingPointError, OverflowError) as error:
        raise ValueError("inventory outside float64 range") from error

    return CloudMoments(
        values=MappingProxyType(values),
        distribution_type=kind,
        volume=particles.volume.copy(),
        dry_air_mass=dry_air_mass.copy(),
        materials=materials,
        water_index=water_index,
        liquid_mass_cutoff=liquid_mass_cutoff,
        eligibility="all_pure_water" if eligible is None else "mask",
        dry_mass=MappingProxyType(dry_mass),
        excluded_number=excluded_number,
        excluded_water=excluded_water,
        excluded_dry_mass=MappingProxyType(excluded_dry),
    )
