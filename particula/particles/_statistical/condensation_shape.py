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


def _close_subgroup_counts(group, counts, totals, *, defer_overflow=False):
    """Conserve known parent counts in newly subdivided endpoint arrays.

    Match the packet cache's reduction order. Only subdivision and weight
    conversion have known totals. After retirement or loss the surviving
    endpoints themselves determine the new count. Unit-weight detachment
    can defer overflowing groups to a different storage scale. Return their
    mask when requested and leave their endpoints untouched.
    """
    if defer_overflow:
        with np.errstate(over="ignore"):
            flank = counts.sum(1)
    else:
        flank = counts.sum(1)
    current = np.bincount(group, weights=flank, minlength=len(totals))
    changed = current != totals
    overflow = None
    if defer_overflow:
        overflow = ~np.isfinite(current)
        changed[overflow] = False
    if changed.any():
        _correct_flank_totals(group, counts, totals, flank, changed)
    return overflow


def _flank_sum_matches(left, right, required):
    """Check whether a trial sum rounds to the finite parent or subtotal.

    At the float64 ceiling a halfway tie can round to infinity. Use Python
    floats only for this comparison so that the trial fails the equality
    check and reaches the one-spacing correction even under NumPy's raise mode.
    """
    return float(left) + float(right) == required


def _correct_flank_totals(group, counts, totals, flank, changed):
    """Correct finite flanks even if their initial sum rounds to infinity."""
    edges = np.flatnonzero(changed[group])
    if (
        not np.isfinite(totals).all()
        or np.any(flank <= 0)
        or not np.isfinite(flank[edges]).all()
    ):
        raise ValueError("invalid statistical subgroup or flank count")

    # Transport can interleave groups. Keep their internal order, including
    # when a tiny trailing flank is the only carrier of a material.
    edges = edges[np.argsort(group[edges], kind="stable")]
    corrected = flank.copy()
    for indices in np.split(edges, np.flatnonzero(np.diff(group[edges])) + 1):
        values = flank[indices]
        prefix = None
        largest = np.maximum.accumulate(values)
        required = float(totals[group[indices[0]]])
        for i in range(len(indices) - 1, -1, -1):
            # Put the residual on a largest flank. For smaller trailing
            # flanks, work backwards to the subtotal they need instead.
            if values[i] == largest[i]:
                # The first such flank in reverse order is the rightmost
                # maximum. Including it can overflow the uncorrected sum.
                if prefix is None:
                    prefix = np.cumsum(values[:i])
                before = prefix[i - 1] if i else 0.0
                amount = required - before
                # Share a downward residual across flanks if concentrating
                # it here would leave too little for both live endpoints.
                if i and amount < 2 * _MIN_POSITIVE_COUNT:
                    minimum = _MIN_POSITIVE_COUNT * np.count_nonzero(
                        counts[indices[i]]
                    )
                    if amount < minimum:
                        corrected[indices[i]] = minimum
                        required -= minimum
                        continue
                corrected[indices[i]] = amount
                if _flank_sum_matches(before, amount, required):
                    break
                required = np.nextafter(before, required - amount)
            else:
                subtotal = required - values[i]
                if not _flank_sum_matches(subtotal, values[i], required):
                    # Halfway tie: move the smaller addend one spacing
                    # toward the exact complement of the rounded subtotal.
                    corrected[indices[i]] = np.nextafter(
                        values[i], required - subtotal
                    )
                required = subtotal

    _split_corrected_flanks(counts, flank, corrected)


def _split_corrected_flanks(
    counts, flank, corrected, minimum=_MIN_POSITIVE_COUNT
):
    """Preserve the linear density and use a complement for the exact sum."""
    edge = np.flatnonzero(corrected != flank)
    pair = counts[edge]
    small = pair.argmin(1)
    share = pair.min(1) / flank[edge]
    large = corrected[edge] - corrected[edge] * share
    # Keep a live smaller endpoint normal where the flank can support
    # both ends. A genuinely insufficient total still fails validation.
    limit = (pair.min(1) >= minimum) & (corrected[edge] - large < minimum)
    if limit.any():
        total = corrected[edge[limit]]
        upper = total - minimum
        # The larger endpoint can have coarser spacing. If subtraction
        # rounded up, use the greatest float that leaves the minimum.
        rounded_up = total - upper < minimum
        upper[rounded_up] = np.nextafter(upper[rounded_up], minimum)
        large[limit] = upper
    counts[edge, 1 - small] = large
    counts[edge, small] = corrected[edge] - large


@np.errstate(under="ignore")
def _stored_minimum(scale):
    """Get the smallest normal stored count that stays normal at scale."""
    tiny = _MIN_POSITIVE_COUNT
    minimum = np.maximum(tiny, tiny / scale)
    previous = np.nextafter(minimum, tiny)
    return np.where(
        previous * scale >= tiny,
        previous,
        np.where(
            minimum * scale < tiny, np.nextafter(minimum, np.inf), minimum
        ),
    )


def _reserve_flank_counts(pair, required, minimum):
    """Reserve each live endpoint's floor before assigning the residual."""
    pair[(pair > 0) & (pair < minimum)] = minimum
    floor = minimum * np.count_nonzero(pair, axis=1)
    # Sum in packet order. Subtracting rounded flanks backwards alone
    # can leave the leading flanks below their minimum feasible sum.
    prefix = np.cumsum(floor)
    if prefix[-1] > required:
        return False
    flank = pair.sum(1)
    corrected = flank.copy()
    for i in range(len(pair) - 1, 0, -1):
        before = max(required - flank[i], prefix[i - 1])
        if not _flank_sum_matches(before, flank[i], required):
            corrected[i] = max(floor[i], required - before)
            # At a halfway tie either adjacent prefix can give an exact
            # complement. At the prefix floor only the larger one can.
            if not _flank_sum_matches(before, corrected[i], required):
                for bound in (prefix[i - 1], required):
                    adjacent = np.nextafter(before, bound)
                    amount = max(floor[i], required - adjacent)
                    if _flank_sum_matches(adjacent, amount, required):
                        before, corrected[i] = adjacent, amount
                        break
                else:
                    return False
        required = before
    corrected[0] = required
    _split_corrected_flanks(pair, flank, corrected, minimum)
    return True


def _close_refined_counts(group, counts, packet, row_weights):
    """Keep a downward correction from consuming a live endpoint's minimum."""
    totals = packet["count"]
    original = counts.copy()
    _close_subgroup_counts(group, counts, totals)
    floors = None
    if row_weights is not None and np.any(row_weights < 1):
        floors = _stored_minimum(row_weights)[packet["row"]]
    minimum = _MIN_POSITIVE_COUNT if floors is None else floors[group, None]
    unsafe = ((original > 0) & (counts < minimum)).any(1)
    if not unsafe.any():
        return
    for parent in np.unique(group[unsafe]):
        edges = group == parent
        pair = original[edges]
        floor = _MIN_POSITIVE_COUNT if floors is None else floors[parent]
        live = pair > 0
        # Redistribute only the correction. Never lift a genuinely
        # undersized subdivision at the expense of another material.
        if np.any(pair[live] < floor):
            raise ValueError(
                "insufficient count for refined statistical endpoints"
            )
        if (
            not _reserve_flank_counts(pair, totals[parent], floor)
            or np.any(pair[live] < floor)
            or np.cumsum(pair.sum(1))[-1] != totals[parent]
        ):
            raise ValueError(
                "insufficient count for refined statistical endpoints"
            )
        counts[edges] = pair


def _refine_flanks(packet, intervals, *, row_weights=None):
    """Subdivide live nondegenerate flanks into equal-number intervals.

    Args:
        packet: Existing shape with affine per-member masses on each segment.
        intervals: Minimum requested subdivisions per original flank.
        row_weights: Optional physical multiplicity of each stored row.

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
    group = packet["edge_group"][edge]
    _close_refined_counts(group, new_count, packet, row_weights)
    # Round to nearest, ties to even, without converting large point budgets
    # to float when another flank in the same parcel needs refinement.
    divisors = parts.astype(np.uint64)
    draws, remainder = np.divmod(
        packet["draws"].astype(np.uint64, copy=False), divisors
    )
    twice = 2 * remainder
    draws += (twice > divisors) | ((twice == divisors) & (draws % 2 == 1))
    draws = np.maximum(1, draws).astype(packet["draws"].dtype, copy=False)
    return _get_shape_packet(
        packet["registry"],
        packet["rho"],
        packet["row"],
        packet["charge"],
        group,
        np.maximum(mass, 0),
        new_count,
        draws[edge],
        resolution=packet["resolution"][edge] * parts[edge],
        controller=packet["controller"],
        exchange_origin=packet.get("exchange_origin"),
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
    # A flank has exactly two endpoints. Keep their original addition
    # order without allocating a third axis for the weighted masses.
    endpoints = packet["node_mass"]
    counts = packet["node_count"]
    mass = endpoints[:, 0] * counts[:, 0, None]
    mass += endpoints[:, 1] * counts[:, 1, None]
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
    exchange_origin=None,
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
        exchange_origin: Optional network identity for each surviving or new
            subgroup. Flank refinement leaves these identities unchanged.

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
    if exchange_origin is not None:
        packet["exchange_origin"] = exchange_origin.copy()
    _populate_shape_caches(packet)
    return packet


def _populate_shape_caches(packet):
    """Derive counts, inventories and dry diameters from endpoints."""
    row, group = packet["row"], packet["edge_group"]
    count, density = packet["node_count"], packet["rho"]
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


def _coarsen_ranks(centers, slopes, max_ranks):
    """Coarsen nine fitted chemistry ranks into at most ``max_ranks`` groups.

    Args:
        centers: Per-rank dry species mass fractions of shape ``(G, 9, S)``.
        slopes: Per-rank conditional chemistry slopes of shape ``(G, 9, S)``.
        max_ranks: Target rank count in ``1..9``, or ``None`` for all ranks.

    Returns:
        Coarsened ``(centers, slopes, weights)`` preserving exact subgroup mean
        composition and conditional chemistry slope.
    """
    n_groups, n_ranks, n_species = centers.shape
    if max_ranks is None or max_ranks >= n_ranks:
        return centers, slopes, np.full(n_ranks, 1.0 / n_ranks)
    if (
        isinstance(max_ranks, bool)
        or not isinstance(max_ranks, Integral)
        or max_ranks < 1
    ):
        raise ValueError("max_ranks must be a positive integer or None")
    if max_ranks == 1:
        return (
            centers.mean(axis=1, keepdims=True),
            slopes.mean(axis=1, keepdims=True),
            np.array([1.0], dtype=float),
        )
    diff = centers - centers.mean(axis=1, keepdims=True)
    dominant = np.argmax((diff * diff).sum(axis=1), axis=1)
    projection = diff[np.arange(n_groups), :, dominant]
    order = np.argsort(projection, axis=1)
    splits = np.array_split(np.arange(n_ranks), int(max_ranks))
    g_index = np.arange(n_groups)[:, None]
    coarsened_centers = np.empty((n_groups, len(splits), n_species))
    coarsened_slopes = np.empty((n_groups, len(splits), n_species))
    weights = np.empty(len(splits), dtype=float)
    for idx, chunk in enumerate(splits):
        selected = order[:, chunk]
        coarsened_centers[:, idx] = centers[g_index, selected].mean(axis=1)
        coarsened_slopes[:, idx] = slopes[g_index, selected].mean(axis=1)
        weights[idx] = len(chunk) / n_ranks
    return coarsened_centers, coarsened_slopes, weights


def _build_flank_arrays(vertices, mode, number, rank_weights, max_ranks):
    """Expand rank vertices into oriented flank group, mass and count arrays."""
    if vertices.shape[1] == 1:
        verts = vertices[:, 0, :, :]
        mode_1d = mode[:, 0]
        group_ids = np.arange(len(number), dtype=int)
        all_groups, all_masses, all_counts = [], [], []
        for mask, outer, share in (
            (mode_1d > 0, 0, mode_1d),
            ((1.0 - mode_1d) > 0, 2, 1.0 - mode_1d),
        ):
            if not mask.any():
                continue
            mult = number[mask] * share[mask]
            endpoints = np.stack(
                (verts[mask, outer, :], verts[mask, 1, :]), axis=1
            )
            counts = mult[:, None] * np.array([1.0 / 3.0, 2.0 / 3.0])
            point = (endpoints[:, 0] == endpoints[:, 1]).all(axis=1)
            if point.any():
                counts[point, 1] = mult[point]
                counts[point, 0] = 0.0
                endpoints[point, 0] = 0.0
            all_groups.append(group_ids[mask])
            all_masses.append(endpoints)
            all_counts.append(counts)
        group = np.concatenate(all_groups)
        mass = np.concatenate(all_masses)
        count = np.concatenate(all_counts)
        order = np.argsort(group, kind="stable")
        return group[order], mass[order], count[order]

    all_groups, all_masses, all_counts = [], [], []
    use_unique = max_ranks is None or max_ranks >= 9
    for subgroup, ranks in enumerate(vertices):
        if use_unique:
            unique, repeats = np.unique(ranks, axis=0, return_counts=True)
            weights_r = repeats / len(ranks)
        else:
            unique = ranks
            weights_r = rank_weights
        for outer, share in (
            (0, mode[subgroup, 0]),
            (2, 1 - mode[subgroup, 0]),
        ):
            if share <= 0:
                continue
            multiplicity = number[subgroup] * share * weights_r
            endpoints = unique[:, [outer, 1], :].copy()
            counts = multiplicity[:, None] * np.array([1 / 3, 2 / 3])
            point = (endpoints[:, 0] == endpoints[:, 1]).all(axis=1)
            counts[point, 1] = multiplicity[point]
            counts[point, 0] = 0
            endpoints[point, 0] = 0
            all_groups.append(np.full(len(unique), subgroup, dtype=int))
            all_masses.append(endpoints)
            all_counts.append(counts)
    return (
        np.concatenate(all_groups),
        np.concatenate(all_masses),
        np.concatenate(all_counts),
    )


def _get_condensation_shape(packet, *, max_ranks=1):
    """Decode exact members or fitted subgroups into positive triangle flanks.

    By default (``max_ranks=1``), each subgroup's nine chemistry ranks are
    combined into its exact mean composition while preserving its conditional
    chemistry slope along both mass-triangle flanks (at most 3 evaluation nodes
    per subgroup). Pass ``max_ranks=9`` or ``max_ranks=None`` to retain all
    distinct chemistry ranks.

    Args:
        packet: Immutable fitted packet or an already advected packet.
        max_ranks: Maximum chemistry ranks per subgroup (default ``1``).

    Returns:
        Version-four shape. A previously advected packet is reused read-only.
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
    elif len(number) == 0:
        species = len(packet["rho"])
        group = np.empty(0, dtype=int)
        mass = np.empty((0, 2, species + 1), dtype=float)
        count = np.empty((0, 2), dtype=float)
        draws = np.empty(0, dtype=np.int64)
    else:
        decoded, mode, low, span, centers, slopes = _get_triangle_basis(packet)
        centers, slopes, rank_weights = _coarsen_ranks(
            centers, slopes, max_ranks
        )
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
        group, mass, count = _build_flank_arrays(
            vertices, mode, number, rank_weights, max_ranks
        )
        draws = np.maximum(1, np.rint(count.sum(1))).astype(np.int64)
        _close_subgroup_counts(group, count, number)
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


def _pack_draw_budgets(totals: list[int]) -> np.ndarray:
    """Store exact per-segment sums in one integer dtype supported by v4."""
    largest = max(totals, default=0)
    if largest > np.iinfo(np.uint64).max:
        raise OverflowError("projected diagnostic draw budget exceeds uint64")
    dtype = np.int64 if largest <= np.iinfo(np.int64).max else np.uint64
    return np.asarray(totals, dtype=dtype)


def _sum_draw_budgets(draws, destination, size):
    """Sum incoming flank budgets independently of physical multiplicity."""
    # Positive budgets make this a bound on every partial sum. Convert
    # before adding since NumPy promotes mixed uint64 and int64 to float64.
    if int(draws.max(initial=0)) * len(draws) <= np.iinfo(np.int64).max:
        totals = np.zeros(size, dtype=np.int64)
        np.add.at(totals, destination, draws.astype(np.int64, copy=False))
        return totals

    # A large global bound need not imply overflow in any one segment.
    exact = [0] * size
    for index, budget in zip(destination, draws, strict=True):
        exact[index] += int(budget)
    return _pack_draw_budgets(exact)


def compress_shape_packet(packet, *, mode="flank"):
    """Project an evolved or refined v4 shape to bounded quadrature nodes.

    Conserves exact represented particle count, every dry species mass, liquid
    water mass and signed charge per subgroup (or per ``(row, charge)`` class
    in ``row`` mode). Each projected segment inherits the sum of the
    diagnostic draw budgets of the flanks it replaces.

    Args:
        packet: Validated v3 or v4 statistical packet.
        mode: Target compression level:
            - ``"flank"``: at most two flanks (<=3 nodes) per subgroup;
              subgroups with >2 flanks are projected to a single mass-ordered
              two-endpoint segment preserving exact subgroup inventory.
            - ``"subgroup"``: one integral-mean point per subgroup (<=G nodes).
            - ``"row"``: one integral-mean point per ``(row, charge)`` class
              (<=R nodes for uniform-charge rows).

    Returns:
        Bounded version-four packet with exact conserved inventories.

    Raises:
        ValueError: The mode is invalid or a row and charge class has a
            nonfinite count.
        OverflowError: A projected segment requires more diagnostic draws
            than a version-four packet can store as an unsigned 64-bit integer.
    """
    if mode not in ("flank", "subgroup", "row"):
        raise ValueError("mode must be 'flank', 'subgroup', or 'row'")
    shape = _get_condensation_shape(packet)
    n_groups = len(shape["row"])
    n_materials = len(shape["rho"]) + 1
    if n_groups == 0:
        return shape

    # Detachment folds physical row weights into counts. Only the incoming
    # flank budgets describe how many diagnostic members to sample.
    edge_group = shape["edge_group"]
    draws = shape["draws"]

    if mode == "subgroup":
        inv = _get_node_inventory(shape)
        counts = shape["count"]
        mean_mass = inv / counts[:, None]
        mass = np.zeros((n_groups, 2, n_materials), dtype=float)
        mass[:, 1, :] = mean_mass
        node_count = np.zeros((n_groups, 2), dtype=float)
        node_count[:, 1] = counts
        return _get_shape_packet(
            shape["registry"],
            shape["rho"],
            shape["row"].copy(),
            shape["charge"].copy(),
            np.arange(n_groups, dtype=int),
            mass,
            node_count,
            _sum_draw_budgets(draws, edge_group, n_groups),
            controller=bool(shape["controller"]),
            exchange_origin=shape.get("exchange_origin"),
        )

    if mode == "row":
        inv = _get_node_inventory(shape)
        counts = shape["count"]
        keys = np.column_stack((shape["row"], shape["charge"]))
        unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
        n_classes = len(unique_keys)
        class_counts = np.bincount(inverse, weights=counts, minlength=n_classes)
        if not np.isfinite(class_counts).all():
            raise ValueError("nonfinite statistical row count")
        class_inv = _sum_by_group(inverse, inv, n_classes)
        mean_mass = class_inv / class_counts[:, None]
        mass = np.zeros((n_classes, 2, n_materials), dtype=float)
        mass[:, 1, :] = mean_mass
        node_count = np.zeros((n_classes, 2), dtype=float)
        node_count[:, 1] = class_counts
        return _get_shape_packet(
            shape["registry"],
            shape["rho"],
            unique_keys[:, 0].astype(np.int64),
            unique_keys[:, 1].astype(np.int64),
            np.arange(n_classes, dtype=int),
            mass,
            node_count,
            _sum_draw_budgets(draws, inverse[edge_group], n_classes),
            controller=bool(shape["controller"]),
        )

    # mode == "flank": keep subgroups with <= 2 flanks untouched, and project
    # expanded subgroups (> 2 flanks) to one inventory-exact linear segment.
    flanks_per_group = np.bincount(edge_group, minlength=n_groups)
    if np.all(flanks_per_group <= 2):
        return shape
    node_mass = shape["node_mass"]
    node_count = shape["node_count"]
    out_groups, out_masses, out_counts, out_draws = [], [], [], []
    for g in range(n_groups):
        sel = np.flatnonzero(edge_group == g)
        if len(sel) <= 2:
            out_groups.append(np.full(len(sel), g, dtype=int))
            out_masses.append(node_mass[sel])
            out_counts.append(node_count[sel])
            out_draws.extend(draws[sel].tolist())
            continue
        # Flatten active endpoints in this subgroup, sort by total mass, and
        # split at the exact 50% count quantile into two halves.
        g_mass = node_mass[sel].reshape(-1, n_materials)
        g_count = node_count[sel].ravel()
        pos = g_count > 0
        g_mass = g_mass[pos]
        g_count = g_count[pos]
        order = np.argsort(g_mass.sum(axis=1), kind="stable")
        g_mass = g_mass[order]
        g_count = g_count[order]
        total_count = shape["count"][g]
        half = 0.5 * total_count
        # Only the first crossing of half the finite parent is used.
        # A later prefix in mass order can overflow even though the
        # packet-order sum is finite.
        with np.errstate(over="ignore"):
            cum = np.cumsum(g_count)
        split_idx = int(np.searchsorted(cum, half, side="left"))
        lo_count = g_count[:split_idx].copy()
        lo_mass = g_mass[:split_idx]
        rem_lo = half - float(lo_count.sum())
        hi_count = g_count[split_idx + 1 :].copy()
        hi_mass = g_mass[split_idx + 1 :]
        rem_hi = g_count[split_idx] - rem_lo
        lo_inv = (lo_count[:, None] * lo_mass).sum(axis=0) + rem_lo * g_mass[
            split_idx
        ]
        hi_inv = rem_hi * g_mass[split_idx] + (hi_count[:, None] * hi_mass).sum(
            axis=0
        )
        mu_lo = np.maximum(0.0, lo_inv / half)
        mu_hi = np.maximum(0.0, hi_inv / half)
        if np.array_equal(mu_lo, mu_hi):
            ep_mass = np.zeros((1, 2, n_materials), dtype=float)
            ep_mass[0, 1] = mu_hi
            ep_count = np.array([[0.0, total_count]], dtype=float)
        else:
            ep_mass = np.stack((mu_lo, mu_hi), axis=0)[None, :, :]
            ep_count = np.array([[half, half]], dtype=float)
        out_groups.append(np.array([g], dtype=int))
        out_masses.append(ep_mass)
        out_counts.append(ep_count)
        out_draws.append(sum(draws[sel].tolist()))
    return _get_shape_packet(
        shape["registry"],
        shape["rho"],
        shape["row"].copy(),
        shape["charge"].copy(),
        np.concatenate(out_groups),
        np.concatenate(out_masses),
        np.concatenate(out_counts),
        _pack_draw_budgets(out_draws),
        controller=bool(shape["controller"]),
        exchange_origin=shape.get("exchange_origin"),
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


def _get_shape_size_moments(packet, diameter, weights):
    """Integrate each flank before combining physical counts or dry masses.

    Args:
        packet: Evolved statistical shape in dry material order.
        diameter: Inclusive dry size thresholds (m).
        weights: Physical multiplicity per subgroup.

    Returns:
        Dry outer mass and mass change (kg per member), physical counts,
        cumulative probabilities and first moments by flank and threshold.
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
    return outer, change, count, probability, first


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
    outer, change, count, probability, first = _get_shape_size_moments(
        packet, diameter, weights
    )
    intercept, gradient = _get_number_density(packet["node_count"])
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


def _get_draw_repeats(draws):
    """Check the combined array length only when a sample is requested."""
    limit = np.iinfo(np.intp).max
    if int(draws.max(initial=0)) * len(draws) > limit:
        if sum(map(int, draws)) > limit:
            raise OverflowError(
                "diagnostic draw total exceeds NumPy index range"
            )
    return draws.astype(np.intp, copy=False)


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
    draws = _get_draw_repeats(packet["draws"])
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


def _validate_shape(packet, species, *, verify_cache=True):
    """Validate a version-four packet and optionally recompute cached inventory.

    Args:
        packet: Statistical packet read from memory or an archive.
        species: Number of dry material columns.
        verify_cache: Recompute derived count, total, water and target fields
            to verify consistency with endpoint arrays.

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
    if "exchange_origin" in packet:
        expected.add("exchange_origin")
        origin = packet["exchange_origin"]
        if (
            not isinstance(origin, np.ndarray)
            or origin.dtype != np.int64
            or origin.ndim != 1
            or np.any(origin < 0)
            or np.unique(origin).size != origin.size
            or origin.shape != np.shape(packet.get("row"))
        ):
            raise ValueError("invalid statistical exchange subgroup IDs")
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
    if verify_cache:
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
