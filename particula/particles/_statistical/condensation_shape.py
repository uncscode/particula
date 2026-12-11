"""Piecewise-linear transport of the two flanks of a fitted mass triangle.

Each flank runs from its outside endpoint to the mode. Its normalized number
density in that coordinate is 2t on [0, 1]. The two linear shape functions
therefore carry 1/3 and 2/3 of the flank count. Advancing their physical mass
vectors advances size, water and composition without drawing physical members.
"""

from numbers import Integral

import numpy as np

from particula.particles._statistical.integrals import _get_triangle_basis

# Integrate the nonlinear dry-diameter moment on each affine mass segment.
_diameter_abscissa, _diameter_weight = np.polynomial.legendre.leggauss(24)
_DIAMETER_NODES = (_diameter_abscissa + 1) / 2
_DIAMETER_WEIGHTS = _diameter_weight / 2
_MIN_POSITIVE_COUNT = float(np.finfo(np.float64).tiny)


def _get_number_density(count):
    """Recover the linear number density on each segment.

    Args:
        count: Physical weights for the two endpoints of each interval.

    Returns:
        Intercept and gradient on the unit coordinate.
    """
    mean = count[:, 1] / count.sum(1)
    # With only one surviving endpoint both geometry coordinates coincide.
    mean = np.where((count > 0).all(1), mean, 0.5)
    return np.clip(4 - 6 * mean, 0.0, 2.0), np.clip(12 * mean - 6, -2.0, 2.0)


def _get_probability_coordinates(quantile, intercept, gradient):
    """Invert a linear number density on the unit interval.

    Args:
        quantile: Cumulative number probability.
        intercept: Density at the beginning of the interval.
        gradient: Slope of the normalized density.

    Returns:
        Coordinates corresponding to the supplied probabilities.
    """
    denominator = intercept + np.sqrt(
        np.maximum(intercept**2 + 2 * gradient * quantile, 0.0)
    )
    return np.divide(
        2 * quantile,
        denominator,
        out=np.zeros_like(quantile + denominator),
        where=denominator > 0,
    )


def _refine_flanks(packet, intervals):
    """Subdivide live nondegenerate flanks into equal-number intervals.

    Args:
        packet: Existing shape with affine per-member masses on each segment.
        intervals: Minimum requested subdivisions per original flank.

    Returns:
        Statistically equivalent continuous initial shape, with additional
        physical solver nodes where refinement is needed. Rebinding the same
        resolution leaves the segment count unchanged.
    """
    if (
        isinstance(intervals, bool)
        or not isinstance(intervals, Integral)
        or intervals < 1
    ):
        raise ValueError("flank intervals must be a positive integer")
    count = packet["node_count"]
    parts = np.where(
        (count > 0).all(1),
        np.maximum(1, np.ceil(intervals / packet["resolution"]).astype(int)),
        1,
    )
    if not np.any(parts > 1):
        return packet
    outer, change, edge_count = _get_edge_geometry(packet)
    intercept, gradient = _get_number_density(count)
    edge = np.repeat(np.arange(len(count)), parts)
    offset = np.arange(len(edge)) - np.repeat(np.cumsum(parts) - parts, parts)

    def coordinates(offsets):
        """Map subinterval probability boundaries to the parent segment."""
        return _get_probability_coordinates(
            offsets / parts[edge], intercept[edge], gradient[edge]
        )

    low, high = coordinates(offset), coordinates(offset + 1)
    low_density = intercept[edge] + gradient[edge] * low
    high_density = intercept[edge] + gradient[edge] * high
    mean = (low_density + 2 * high_density) / (3 * (low_density + high_density))
    new_count = (edge_count[edge] / parts[edge])[:, None] * np.column_stack(
        (1 - mean, mean)
    )
    mass = (
        outer[edge, None, :]
        + np.stack((low, high), axis=1)[:, :, None] * change[edge, None, :]
    )
    unchanged = parts[edge] == 1
    mass[unchanged] = packet["node_mass"][edge[unchanged]]
    new_count[unchanged] = count[edge[unchanged]]
    return _get_shape_packet(
        packet["registry"],
        packet["rho"],
        packet["row"],
        packet["charge"],
        packet["edge_group"][edge],
        np.maximum(mass, 0),
        new_count,
        np.maximum(1, np.rint(packet["draws"][edge] / parts[edge])).astype(int),
        resolution=packet["resolution"][edge] * parts[edge],
        controller=packet["controller"],
    )


def _sum_by_group(group, values, length):
    """Sum trailing inventory axes into each group.

    Args:
        group: Group index for each leading-axis entry.
        values: Extensive quantities to add.
        length: Number of output groups, including empty groups.

    Returns:
        Group totals with all trailing axes preserved.
    """
    result = np.zeros((length, *values.shape[1:]), dtype=float)
    np.add.at(result, group, values)
    return result


def _get_initial_cloud_allocation(packet, row_weights):
    """Calculate the cloud allocation preceding the first physical change.

    Args:
        packet: Triangle shape before the first physical update.
        row_weights: Source multiplicity for each fitted row.

    Returns:
        Cloud allocation fraction using the transport controller's wet
        diameter and represented-number definition.
    """
    inventory = _get_node_inventory(packet)
    if len(packet["count"]) == 0:
        return 0.0
    wet_volume = (
        inventory[:, :-1] @ (1 / packet["rho"]) + inventory[:, -1] / 1000.0
    ) / packet["count"]
    weighted = packet["count"] * row_weights[packet["row"]]
    if not weighted.any():
        return 0.0
    cloudy = (wet_volume >= np.pi / 6 * (2e-6) ** 3) & (inventory[:, -1] > 0)
    scaled = min(1.0, weighted[cloudy].sum() / weighted.sum() / 0.08)
    return scaled**2 * (3 - 2 * scaled)


def _get_node_inventory(packet):
    """Get subgroup inventories before applying row multiplicity.

    Args:
        packet: Evolved shape packet with material masses and counts.

    Returns:
        Kilograms by subgroup and material, including liquid water.
    """
    mass = (packet["node_mass"] * packet["node_count"][:, :, None]).sum(1)
    return _sum_by_group(packet["edge_group"], mass, len(packet["row"]))


def _get_shape_packet(
    registry,
    density,
    row,
    charge,
    group,
    mass,
    count,
    draws,
    *,
    resolution=None,
    controller=False,
):
    """Build transport geometry and its derived row and subgroup inventories.

    Args:
        registry: Ordered stable dry species IDs.
        density: Dry species densities in kg/m³.
        row: Live row for each subgroup.
        charge: Elementary charges per member of each subgroup.
        group: Subgroup owning each oriented triangle flank.
        mass: Per-member endpoint masses (flanks, 2, dry species + water), kg.
        count: Endpoint counts per unit source weight (flanks, 2).
        draws: Diagnostic sample budget for each flank.
        resolution: Number of spatial subdivisions of each original flank.
        controller: Whether the previous transport allocation is initialized.

    Returns:
        Version-four packet with authoritative endpoint state and derived
        count, dry kg, water kg and dry diameter for each occupied group.
    """
    packet = dict(
        version=np.array(4, dtype=np.uint8),
        registry=registry.copy(),
        rho=density.copy(),
        row=row,
        charge=charge,
        edge_group=group,
        node_mass=mass,
        node_count=count,
        draws=draws,
        resolution=np.ones(len(group), dtype=np.int64)
        if resolution is None
        else resolution,
        controller=np.array(controller, dtype=bool),
    )
    physical = _get_node_inventory(packet)
    groups = len(row)
    rows = int(row[-1]) + 1 if groups else 0
    packet["count"] = np.bincount(
        group, weights=count.sum(1), minlength=groups
    ).astype(float)
    packet["total"] = np.bincount(
        row, weights=physical[:, :-1].sum(1), minlength=rows
    ).astype(float)
    packet["water"] = np.bincount(
        row, weights=physical[:, -1], minlength=rows
    ).astype(float)
    outer, change, edge_count = _get_edge_geometry(packet)
    dry, delta = outer[:, :-1].sum(1), change[:, :-1].sum(1)
    volume = outer[:, :-1] @ (1 / density)
    volume_delta = change[:, :-1] @ (1 / density)
    intercept, gradient = _get_number_density(count)
    numerator = np.zeros(len(group))
    for coordinate, weight in zip(
        _DIAMETER_NODES, _DIAMETER_WEIGHTS, strict=True
    ):
        size = np.cbrt(
            6 / np.pi * np.maximum(volume + coordinate * volume_delta, 0.0)
        )
        numerator += (
            weight
            * (intercept + gradient * coordinate)
            * (dry + coordinate * delta)
            * size
        )
    moment = np.bincount(
        group, weights=numerator * edge_count, minlength=groups
    )
    dry_total = physical[:, :-1].sum(1)
    packet["target"] = np.divide(
        moment, dry_total, out=np.zeros(groups), where=dry_total > 0
    )
    return packet


def _get_condensation_shape(packet):
    """Decode exact members or fitted ranks into positive triangle flanks.

    Args:
        packet: Immutable fitted packet or an already advected packet.

    Returns:
        Version-four shape. A previously advected packet is reused read-only.
        Identical chemistry ranks coincide and use a single weighted shape.
    """
    if "node_mass" in packet:
        return packet
    number = packet["count"]
    if "exact_mass" in packet:
        values = np.column_stack((packet["exact_mass"], packet["water"]))
        mass = np.stack((np.zeros_like(values), values), axis=1)
        count = np.column_stack((np.zeros(len(values)), number))
        group = np.arange(len(values))
        draws = np.ones(len(values), dtype=int)
    else:
        decoded, mode, low, span, centers, slopes = _get_triangle_basis(packet)
        relative_mass = np.concatenate(
            (low, low + span * mode, low + span), axis=1
        )
        mean = decoded["total"] / number
        # Mass is affine in relative dry mass for each conditional rank.
        dry = mean[:, None, None, None] * (
            (centers + slopes)[:, :, None, :] * relative_mass[:, None, :, None]
            - slopes[:, :, None, :]
        )
        dry = np.maximum(0.0, dry)
        water = np.broadcast_to(
            (decoded["water"] / number)[:, None, None, None],
            (*dry.shape[:-1], 1),
        )
        vertices = np.concatenate((dry, water), axis=3)
        all_groups, all_masses, all_counts = [], [], []
        for subgroup, ranks in enumerate(vertices):
            unique, repeats = np.unique(ranks, axis=0, return_counts=True)
            for outer, share in (
                (0, mode[subgroup, 0]),
                (2, 1 - mode[subgroup, 0]),
            ):
                if share <= 0:
                    continue
                multiplicity = number[subgroup] * share * repeats / len(ranks)
                endpoints = unique[:, [outer, 1], :].copy()
                counts = multiplicity[:, None] * np.array([1 / 3, 2 / 3])
                point = (endpoints[:, 0] == endpoints[:, 1]).all(axis=1)
                counts[point, 1] = multiplicity[point]
                counts[point, 0] = 0
                endpoints[point, 0] = 0
                all_groups.append(np.full(len(repeats), subgroup, dtype=int))
                all_masses.append(endpoints)
                all_counts.append(counts)
        group = np.concatenate(all_groups)
        mass = np.concatenate(all_masses)
        count = np.concatenate(all_counts)
        draws = np.maximum(1, np.rint(count.sum(1))).astype(np.int64)
    return _get_shape_packet(
        packet["registry"],
        packet["rho"],
        packet["row"].copy(),
        packet["charge"].copy(),
        group,
        mass,
        count,
        draws,
    )


def _get_edge_geometry(packet):
    """Get affine geometry, collapsing any retired end.

    Args:
        packet: Evolved shape with two endpoint weights per interval.

    Returns:
        Starting material masses (kg), mass differences and interval counts.
    """
    mass, number = packet["node_mass"], packet["node_count"]
    outer = np.where(number[:, 0, None] > 0, mass[:, 0], mass[:, 1])
    peak = np.where(number[:, 1, None] > 0, mass[:, 1], mass[:, 0])
    return outer, peak - outer, number.sum(1)


def _get_cut_moments(outer, change, intercept, gradient):
    """Integrate the portion of each segment below a threshold.

    Args:
        outer: Signed difference from the threshold at the start.
        change: Difference between the endpoint values.
        intercept: Segment number density at the start.
        gradient: Slope of the segment number density.

    Returns:
        Probability and first coordinate moment where the difference is ≤ 0.
    """
    crossing = np.clip(
        np.divide(-outer, change, out=np.zeros_like(outer), where=change != 0),
        0,
        1,
    )
    intercept, gradient = intercept[:, None], gradient[:, None]
    probability = intercept * crossing + 0.5 * gradient * crossing**2
    first = 0.5 * intercept * crossing**2 + (gradient / 3) * crossing**3
    mean = intercept / 2 + gradient / 3
    constant = change == 0
    return (
        np.where(
            constant,
            outer <= 0,
            np.where(change > 0, probability, 1 - probability),
        ),
        np.where(
            constant,
            mean * (outer <= 0),
            np.where(change > 0, first, mean - first),
        ),
    )


def _get_shape_cdfs(packet, diameter, fraction, weights):
    """Integrate continuously along deformed flanks at inclusive thresholds.

    Args:
        packet: Advected shape packet in local dry material order.
        diameter: Dry diameter thresholds (m).
        fraction: Dry mass fraction thresholds.
        weights: Physical multiplicity per subgroup in the requested parcel.

    Returns:
        Extensive number and species mass (kg) CDFs in native diagnostic order.
    """
    outer, change, count = _get_edge_geometry(packet)
    outer, change = outer[:, :-1], change[:, :-1]
    count = count * weights[packet["edge_group"]]
    intercept, gradient = _get_number_density(packet["node_count"])
    outer_volume = outer @ (1 / packet["rho"])
    volume_change = change @ (1 / packet["rho"])
    diff = outer_volume[:, None] - (np.pi / 6) * diameter**3
    probability, first = _get_cut_moments(
        diff,
        np.broadcast_to(volume_change[:, None], diff.shape),
        intercept,
        gradient,
    )
    size = outer.T @ (count[:, None] * probability) + change.T @ (
        count[:, None] * first
    )
    composition = np.zeros((len(packet["rho"]), len(fraction)))
    dry, dry_change = outer.sum(1), change.sum(1)
    for species in range(len(composition)):
        probability_fraction, first_fraction = _get_cut_moments(
            outer[:, species, None] - dry[:, None] * fraction,
            change[:, species, None] - dry_change[:, None] * fraction,
            intercept,
            gradient,
        )
        composition[species] = (
            count * outer[:, species]
        ) @ probability_fraction + (count * change[:, species]) @ first_fraction
    return dict(
        number=count @ probability,
        dry_mass=size.sum(0),
        species_by_size=size,
        species_by_fraction=composition,
    )


def _draw_shape_members(packet, row_weight, seed):
    """Draw stratified diagnostic members from each positive triangle flank.

    Args:
        packet: Advected shape with endpoint masses in kg.
        row_weight: Source multiplicity per row.
        seed: Independent diagnostic seed.

    Returns:
        Per-member material masses including water, multiplicities and charges.
    """
    outer, change, count = _get_edge_geometry(packet)
    draws = packet["draws"]
    edge = np.repeat(np.arange(len(draws)), draws)
    offsets = np.repeat(np.cumsum(draws) - draws, draws)
    quantile = (
        np.arange(len(edge))
        - offsets
        + np.random.default_rng(seed).random(len(edge))
    ) / draws[edge]
    intercept, gradient = _get_number_density(packet["node_count"])
    coordinate = _get_probability_coordinates(
        quantile, intercept[edge], gradient[edge]
    )
    # Balance each bounded sample about the analytic first moment. Since all
    # material masses are affine in t this closes every species simultaneously.
    realized = (
        np.bincount(edge, weights=coordinate, minlength=len(draws)) / draws
    )
    target = intercept / 2 + gradient / 3
    downward = np.divide(
        target, realized, out=np.ones_like(target), where=realized > 0
    )
    upward = np.divide(
        1 - target, 1 - realized, out=np.ones_like(target), where=realized < 1
    )
    coordinate = np.where(
        realized[edge] > target[edge],
        coordinate * downward[edge],
        1 - (1 - coordinate) * upward[edge],
    )
    group = packet["edge_group"][edge]
    return (
        outer[edge] + coordinate[:, None] * change[edge],
        (count / draws)[edge] * row_weight[packet["row"][group]],
        packet["charge"][group].astype(float),
    )


def _validate_shape(packet, species):
    """Validate a version-four packet and recompute its cached inventory.

    Args:
        packet: Statistical packet read from memory or an archive.
        species: Number of dry material columns.

    Raises:
        ValueError: A material binding, segment, physical value or cache fails.
    """
    expected = {
        "resolution",
        "controller",
        "version",
        "registry",
        "rho",
        "row",
        "charge",
        "edge_group",
        "node_mass",
        "node_count",
        "draws",
        "count",
        "water",
        "total",
        "target",
    }
    if set(packet) != expected or any(
        not isinstance(value, np.ndarray) or not np.isfinite(value).all()
        for value in packet.values()
    ):
        raise ValueError("invalid statistical shape fields")
    row, group = packet["row"], packet["edge_group"]
    mass, count = packet["node_mass"], packet["node_count"]
    if (
        packet["version"].shape != ()
        or packet["version"] != 4
        or packet["controller"].shape != ()
        or packet["controller"].dtype != bool
        or packet["resolution"].shape != group.shape
        or packet["resolution"].dtype.kind not in "iu"
        or np.any(packet["resolution"] < 1)
        or packet["rho"].shape != (species,)
        or np.any(packet["rho"] <= 0)
        or packet["registry"].shape != (species,)
        or len(np.unique(packet["registry"])) != species
        or row.ndim != 1
        or group.ndim != 1
        or packet["charge"].shape != row.shape
        or packet["draws"].shape != group.shape
        or np.any(packet["draws"] < 1)
        or any(
            packet[key].dtype.kind not in "iu"
            for key in ("row", "edge_group", "registry", "charge", "draws")
        )
        or mass.shape != (len(group), 2, species + 1)
        or count.shape != (len(group), 2)
        or mass.dtype != np.float64
        or count.dtype != np.float64
        or np.any(mass < 0)
        or np.any(count < 0)
        or np.any((count > 0) & (count < _MIN_POSITIVE_COUNT))
        or np.any((mass.sum(2) > 0) != (count > 0))
        or np.any(count.sum(1) <= 0)
        or not np.array_equal(np.unique(group), np.arange(len(row)))
        or not np.array_equal(np.unique(row), np.arange(len(packet["total"])))
        or np.any(np.diff(row) < 0)
    ):
        raise ValueError("invalid statistical shape or inventory")
    both = (count > 0).all(1)
    mean = count[both, 1] / count[both].sum(1)
    if np.any((mean < 1 / 3 - 1e-13) | (mean > 2 / 3 + 1e-13)):
        raise ValueError("invalid linear flank weights")
    rebuilt = _get_shape_packet(
        packet["registry"],
        packet["rho"],
        row,
        packet["charge"],
        group,
        mass,
        count,
        packet["draws"],
    )
    if any(
        not np.array_equal(packet[key], rebuilt[key])
        for key in ("count", "total", "water", "target")
    ):
        raise ValueError("inconsistent statistical shape inventory")
