"""Unified packet dispatch, inventory and multiplicity invariants for v3/v4."""

from __future__ import annotations

import numpy as np

from particula.particles._statistical.composition import (
    _get_subgroup_inventories,
)
from particula.particles._statistical.condensation_shape import (
    _draw_shape_members,
    _get_node_inventory,
    _get_shape_cdfs,
    _get_shape_size_moments,
    _sum_by_group,
    _validate_shape,
)
from particula.particles._statistical.integrals import (
    _get_fitted_row_cdfs,
    _get_subgroup_cdfs,
)
from particula.particles._statistical.mass_triangle import (
    _get_closed_species_columns,
)
from particula.particles._statistical.redraw import _draw_statistical_members
from particula.particles.particle_data import ParticleData

PACKET_VERSION_FITTED = 3
PACKET_VERSION_SHAPE = 4
# Smallest positive normal float64 value; subnormal multiplicities or products
# lose precision and can silently underflow to zero during solver packing.
MIN_POSITIVE_COUNT = float(np.finfo(np.float64).tiny)


def is_shape_packet(packet: dict[str, np.ndarray]) -> bool:
    """Return whether a packet uses the version-four shape representation.

    Args:
        packet: Statistical box packet dictionary.

    Returns:
        True for version-four node/flank packets, False for version-three
        fitted or singleton packets.
    """
    if "node_mass" in packet:
        return True
    version = packet.get("version")
    if isinstance(version, np.ndarray) and version.shape == ():
        return int(version) == PACKET_VERSION_SHAPE
    return False


def is_exact_packet(packet: dict[str, np.ndarray]) -> bool:
    """Return whether a packet stores exact version-three singleton rows.

    Args:
        packet: Statistical box packet dictionary.

    Returns:
        True for exact singleton version-three packets.
    """
    return "exact_mass" in packet and not is_shape_packet(packet)


def get_packet_kind(packet: dict[str, np.ndarray]) -> str:
    """Classify a statistical packet into ``shape``, ``exact`` or ``fitted``.

    Args:
        packet: Statistical box packet dictionary.

    Returns:
        Canonical internal representation label.
    """
    if is_shape_packet(packet):
        return "shape"
    if "exact_mass" in packet:
        return "exact"
    return "fitted"


def validate_physical_multiplicities(
    packet: dict[str, np.ndarray],
    row_weights: np.ndarray,
) -> None:
    """Verify finite non-subnormal physical multiplicities across a box.

    Every live row weight, occupied subgroup count and active v4 endpoint
    count must remain finite and at least ``MIN_POSITIVE_COUNT`` both before
    and after multiplying by the row weight.

    Args:
        packet: Validated v3 or v4 box packet.
        row_weights: Per-row physical multiplicity array of shape ``(R,)``.

    Raises:
        ValueError: Any active weight, subgroup count or endpoint count is
            nonfinite or underflows below ``MIN_POSITIVE_COUNT``.
    """
    if len(row_weights) == 0:
        return
    if not np.isfinite(row_weights).all() or np.any(
        row_weights < MIN_POSITIVE_COUNT
    ):
        raise ValueError(
            "statistical row weights must be finite and at least "
            "MIN_POSITIVE_COUNT"
        )
    row_index = packet["row"].astype(np.intp)
    subgroup_weights = row_weights[row_index]
    with np.errstate(over="ignore", under="ignore"):
        subgroup_physical = subgroup_weights * packet["count"]
    if not np.isfinite(subgroup_physical).all() or np.any(
        subgroup_physical < MIN_POSITIVE_COUNT
    ):
        raise ValueError(
            "statistical subgroup physical counts underflow or overflow float64"
        )
    if is_shape_packet(packet):
        node_count = packet["node_count"]
        positive = node_count > 0
        if positive.any():
            if np.any(node_count[positive] < MIN_POSITIVE_COUNT):
                raise ValueError(
                    "statistical endpoint counts must be at least "
                    "MIN_POSITIVE_COUNT"
                )
            edge_weights = subgroup_weights[packet["edge_group"]][:, None]
            with np.errstate(over="ignore", under="ignore"):
                endpoint_physical = (edge_weights * node_count)[positive]
            if not np.isfinite(endpoint_physical).all() or np.any(
                endpoint_physical < MIN_POSITIVE_COUNT
            ):
                raise ValueError(
                    "statistical endpoint physical counts underflow or "
                    "overflow float64"
                )


def validate_packet(
    packet: dict[str, np.ndarray],
    species: int,
    *,
    validate_v3,
    row_weights: np.ndarray | None = None,
) -> int:
    """Validate a v3 or v4 statistical packet and return its occupied row count.

    Args:
        packet: Statistical box packet dictionary.
        species: Number of ordered dry species.
        validate_v3: Validator callable for version-three packets.
        row_weights: Optional live row weights to check physical multiplicity
            bounds after packet schema validation.

    Returns:
        Number of occupied rows in the packet.
    """
    if is_shape_packet(packet):
        _validate_shape(packet, species)
        row_count = len(packet["total"])
    else:
        row_count = validate_v3(packet, species)
    if row_weights is not None:
        if len(row_weights) == row_count:
            validate_physical_multiplicities(packet, row_weights)
    return row_count


def get_active_counts(packet: dict[str, np.ndarray]) -> tuple[int, int]:
    """Return occupied ``(row_count, subgroup_count)`` for any packet version.

    Args:
        packet: Validated v3 or v4 box packet.

    Returns:
        Tuple of live row count and occupied subgroup count.
    """
    return len(packet["total"]), len(packet["count"])


def get_min_subgroup_unit_counts(
    packet: dict[str, np.ndarray],
) -> np.ndarray:
    """Return the smallest positive unit-weight count per occupied subgroup.

    For v4 shape packets, this is the minimum positive ``node_count`` among
    endpoints belonging to each subgroup. For v3 packets, this is the subgroup
    count array. Used to verify that multiplying a candidate parcel weight into
    every subgroup or endpoint stays at or above ``MIN_POSITIVE_COUNT``.

    Args:
        packet: Validated v3 or v4 box packet.

    Returns:
        One-dimensional float64 array of shape ``(G,)``.
    """
    n_groups = len(packet["count"])
    if n_groups == 0:
        return np.zeros(0, dtype=np.float64)
    if is_shape_packet(packet):
        node_count = packet["node_count"]
        edge_min = np.where(node_count > 0, node_count, np.inf).min(axis=1)
        result = np.full(n_groups, np.inf, dtype=np.float64)
        np.minimum.at(result, packet["edge_group"].astype(np.intp), edge_min)
        return result
    return packet["count"].astype(np.float64, copy=True)


def get_row_population(
    packet: dict[str, np.ndarray],
    row_weights: np.ndarray,
) -> np.ndarray:
    """Compute extensive physical particle counts per live row.

    Args:
        packet: Validated v3 or v4 box packet.
        row_weights: Physical multiplicity per live row.

    Returns:
        One-dimensional float64 array of physical counts for each live row.
    """
    row_count = len(row_weights)
    if row_count == 0:
        return np.zeros(0, dtype=np.float64)
    return (
        np.bincount(
            packet["row"].astype(int),
            weights=packet["count"],
            minlength=row_count,
        )
        * row_weights
    )


def get_subgroup_inventory(
    packet: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Decode dry species mass (kg) and liquid water (kg) per subgroup.

    Values are returned at unit source weight without drawing members.

    Args:
        packet: Validated v3 or v4 box packet.

    Returns:
        Tuple ``(dry_mass, water)`` with shapes ``(G, S)`` and ``(G,)``.
    """
    kind = get_packet_kind(packet)
    if kind == "shape":
        inventory = _get_node_inventory(packet)
        return inventory[:, :-1], inventory[:, -1]
    if kind == "exact":
        return packet["exact_mass"], packet["water"]
    decoded = _get_subgroup_inventories(packet)
    fractions = _get_closed_species_columns(
        decoded["free"], decoded["dom"], 1.0
    )
    return decoded["total"][:, None] * fractions, decoded["water"]


def get_row_dry_inventory(
    packet: dict[str, np.ndarray],
    row_weights: np.ndarray,
) -> np.ndarray:
    """Recover represented dry species mass (kg) for each occupied row.

    Args:
        packet: Validated v3 or v4 box packet.
        row_weights: Physical multiplicity per live row.

    Returns:
        Array of shape ``(R, S)`` in kg, including row multiplicities.
    """
    kind = get_packet_kind(packet)
    if kind == "shape":
        return row_weights[:, None] * _sum_by_group(
            packet["row"],
            _get_node_inventory(packet)[:, :-1],
            len(row_weights),
        )
    if kind == "exact":
        return packet["exact_mass"] * row_weights[:, None]
    return (packet["total"] * row_weights)[
        :, None
    ] * _get_closed_species_columns(packet["free"], packet["dom"], 1.0)


def get_mass_weighted_diameter(
    packet: dict[str, np.ndarray],
    row_weights: np.ndarray,
) -> float:
    """Compute the mass-weighted dry diameter (m) of one box.

    Empty boxes and dry-free (water-only) boxes return ``np.nan``.

    Args:
        packet: Validated v3 or v4 box packet.
        row_weights: Physical multiplicity per live row.

    Returns:
        Mass-weighted dry diameter in metres, or ``np.nan`` if no dry mass is
        present.
    """
    if len(row_weights) == 0:
        return float(np.nan)
    kind = get_packet_kind(packet)
    if kind == "shape":
        weights = (
            _get_node_inventory(packet)[:, :-1].sum(1)
            * row_weights[packet["row"]]
        )
        if not weights.any():
            return float(np.nan)
        return float(np.average(packet["target"], weights=weights))
    subgroup_packet = (
        packet if kind == "exact" else _get_subgroup_inventories(packet)
    )
    weights = subgroup_packet["total"] * row_weights[subgroup_packet["row"]]
    if not weights.any():
        return float(np.nan)
    return float(np.average(subgroup_packet["target"], weights=weights))


def _get_exact_distributions(
    packet: dict[str, np.ndarray],
    diameter: np.ndarray,
    fraction: np.ndarray,
    weights: np.ndarray,
) -> dict[str, np.ndarray]:
    """Integrate cumulative distributions for an exact v3 singleton packet."""
    species_count = len(packet["rho"])
    species_masses = packet["exact_mass"]
    masses = weights[:, None] * species_masses
    below = packet["target"][:, None] <= diameter
    number = weights @ below
    dry_mass = masses.sum(axis=1) @ below
    species_by_size = masses.T @ below
    species_by_fraction = np.zeros((species_count, len(fraction)))
    if len(species_masses):
        fractions = species_masses / packet["total"][:, None]
        for species_index in range(species_count):
            species_by_fraction[species_index] = masses[:, species_index] @ (
                fractions[:, species_index, None] <= fraction
            )
    return dict(
        number=number,
        dry_mass=dry_mass,
        species_by_size=species_by_size,
        species_by_fraction=species_by_fraction,
    )


def get_diameter_bin_counts(packet, edges, row_weights):
    """Accumulate physical counts in right-closed dry diameter bins.

    Difference each local CDF before weighting so abundant smaller groups
    cannot erase the contribution of a rare large group by cancellation.

    Args:
        packet: Validated fitted, singleton or evolved statistical box.
        edges: Increasing diameter edges (m).
        row_weights: Physical multiplicity by occupied row.

    Returns:
        Physical particle counts for consecutive pairs of edges.
    """
    kind = get_packet_kind(packet)
    if kind == "exact":
        indices = np.searchsorted(edges, packet["target"], side="left")
        return np.bincount(
            indices, weights=row_weights, minlength=len(edges) + 1
        )[1:-1]
    weights = row_weights[packet["row"]]
    if kind == "shape":
        _, _, weights, cumulative, _ = _get_shape_size_moments(
            packet, edges, weights
        )
    else:
        # Omit the species axes when requesting only the number integral.
        cumulative = _get_subgroup_cdfs(
            packet, (edges, np.empty((0, 0))), species_weighted=False
        )[:, : len(edges)]
    return weights @ np.maximum(np.diff(cumulative, axis=1), 0)


def get_packet_distributions(
    packet: dict[str, np.ndarray],
    diameter: np.ndarray,
    fraction: np.ndarray,
    *,
    row_weights: np.ndarray | None = None,
    subgroup_weights: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Integrate cumulative dry size and composition distributions for a packet.

    Supply either ``row_weights`` (shape ``(R,)``) or ``subgroup_weights``
    (shape ``(G,)``).

    Args:
        packet: Validated v3 or v4 box packet.
        diameter: Ordered nonnegative dry diameter cutoffs (m).
        fraction: Ordered dry species mass-fraction cutoffs in ``[0, 1]``.
        row_weights: Physical multiplicity per live row.
        subgroup_weights: Physical multiplicity per occupied subgroup.

    Returns:
        Dictionary with keys ``number``, ``dry_mass``, ``species_by_size`` and
        ``species_by_fraction``.
    """
    if (row_weights is None) == (subgroup_weights is None):
        raise ValueError(
            "supply exactly one of row_weights or subgroup_weights"
        )
    species_count = len(packet["rho"])
    kind = get_packet_kind(packet)
    if kind == "shape":
        weights = (
            subgroup_weights
            if subgroup_weights is not None
            else row_weights[packet["row"]]  # type: ignore[index]
        )
        return _get_shape_cdfs(packet, diameter, fraction, weights)
    if kind == "exact":
        weights = (
            subgroup_weights if subgroup_weights is not None else row_weights  # type: ignore[assignment]
        )
        assert weights is not None  # noqa: S101
        return _get_exact_distributions(packet, diameter, fraction, weights)
    grid = (diameter, np.tile(fraction, (species_count, 1)))
    if subgroup_weights is not None:
        values = subgroup_weights @ _get_subgroup_cdfs(
            packet, grid, species_weighted=True
        )
    else:
        values = row_weights @ _get_fitted_row_cdfs(  # type: ignore[operator]
            packet, grid, species_weighted=True
        )
    first = len(diameter)
    last = (2 + species_count) * first
    return dict(
        number=values[:first],
        dry_mass=values[first : 2 * first],
        species_by_size=values[2 * first : last].reshape(species_count, first),
        species_by_fraction=values[last:].reshape(species_count, len(fraction)),
    )


def materialize_packet(
    packet: dict[str, np.ndarray],
    row_weights: np.ndarray,
    volume: np.ndarray,
    *,
    seed: int,
    diameter_gain: float,
) -> ParticleData:
    """Materialize a detached resolved single-box population from a packet.

    Args:
        packet: Validated v3 or v4 box packet.
        row_weights: Physical multiplicity per live row.
        volume: Single-element air volume array (m³).
        seed: Nonnegative diagnostic seed.
        diameter_gain: Diameter correction gain for v3 redraws.

    Returns:
        Detached single-box ``ParticleData`` with dry species followed by water.
    """
    kind = get_packet_kind(packet)
    density = np.r_[packet["rho"], 1000.0]
    if kind == "shape":
        values, weights, charges = _draw_shape_members(
            packet, row_weights, seed
        )
        return ParticleData(
            masses=values[None],
            population=weights[None],
            charge=charges[None],
            density=density,
            volume=volume,
            distribution_type="particle_resolved",
        )
    if kind == "exact":
        mass, water, charge = (
            packet["exact_mass"],
            packet["water"],
            packet["charge"],
        )
    else:
        mass, water, charge = _draw_statistical_members(
            packet, seed, diameter_gain
        )
    rows = np.repeat(packet["row"].astype(int), packet["count"].astype(int))
    return ParticleData(
        masses=np.column_stack((mass, water))[None, :, :],
        population=row_weights[rows][None, :].copy(),
        charge=charge.astype(float)[None, :],
        density=density,
        volume=volume,
        distribution_type="particle_resolved",
    )


def validate_node_slots(
    masses: np.ndarray,
    population: np.ndarray,
    charge: np.ndarray,
    *,
    allow_retirement: bool = True,
) -> np.ndarray:
    """Validate solver node slots before restoring a statistical box.

    Active slots (``population > 0``) must have finite non-subnormal counts and
    strictly positive total mass (dry + water > 0; dry-free water-only
    survivors are valid). Retired slots (``population == 0``) must have exact
    zero mass and zero charge.

    Args:
        masses: Node masses of shape ``(slots, species + 1)`` in kg.
        population: Node physical counts of shape ``(slots,)``.
        charge: Node elementary charges of shape ``(slots,)``.
        allow_retirement: Whether zero-population retired slots are permitted.

    Returns:
        Boolean mask of surviving active slots.

    Raises:
        ValueError: A slot is partially zeroed, nonfinite, negative, subnormal
            or retired when retirement is disallowed.
    """
    if (
        not np.isfinite(masses).all()
        or not np.isfinite(population).all()
        or not np.isfinite(charge).all()
        or np.any(masses < 0)
        or np.any(population < 0)
    ):
        raise ValueError("invalid nonfinite or negative statistical node state")
    alive = population > 0
    if not allow_retirement and not alive.all():
        raise ValueError(
            "adaptive statistical condensation does not allow endpoint "
            "retirement"
        )
    if alive.any():
        if np.any(population[alive] < MIN_POSITIVE_COUNT):
            raise ValueError(
                "active statistical node count underflows MIN_POSITIVE_COUNT"
            )
        if np.any(masses[alive].sum(axis=1) <= 0):
            raise ValueError(
                "active statistical node requires positive total dry or water "
                "mass"
            )
    if (~alive).any():
        if np.any(masses[~alive] != 0) or np.any(charge[~alive] != 0):
            raise ValueError(
                "retired statistical node must have exact zero mass and charge"
            )
    return alive
