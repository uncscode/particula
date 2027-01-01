"""Direct, deterministic transport of two fitted statistical populations."""

from copy import deepcopy
from dataclasses import dataclass
from itertools import islice
from numbers import Integral, Real

import numpy as np

from particula.particles._distribution_citations import record
from particula.particles._statistical import packet_ops
from particula.particles._statistical.transport_layout import (
    _get_mandatory_starts,
    _get_priorities,
    _get_rows,
    _move_boundary,
)
from particula.particles.statistical_exchange import _next_exchange_origin
from particula.particles.statistical_particle_data import (
    StatisticalParticleData,
)


@dataclass(frozen=True)
class RegroupResult:
    """Outcome of an allocation check in one box.

    Attributes:
        gap: Allocation gap before the check, in points.
        remaining_gap: Gap after updating the applied allocation, in points.
        requested: Row moves requested by the controller.
        moved: Feasible row moves performed.
    """

    gap: float
    remaining_gap: float
    requested: int
    moved: int


def _get_unit_interval(value, name):
    """Validate a scalar fraction for exchange or allocation.

    Args:
        value: Candidate unitless real scalar.
        name: Quantity named in a validation error.

    Returns:
        Finite float in the closed unit interval.

    Raises:
        ValueError: The input lies outside its scalar domain.
    """
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not 0 <= value <= 1
    ):
        raise ValueError(f"{name} must be a finite fraction in [0, 1]")
    return float(value)


def _get_allocation_update(applied, target, threshold, core):
    """Move one quarter of the remaining allocation gap at each trigger.

    Args:
        applied: Current allocation fraction.
        target: Requested allocation fraction.
        threshold: Finite nonnegative trigger in allocation points.
        core: Statistical core row budget.

    Returns:
        Updated allocation and the requested number of direct moves.
    """
    if (
        isinstance(threshold, (bool, np.bool_))
        or not isinstance(threshold, Real)
        or not np.isfinite(threshold)
        or threshold < 0
    ):
        raise ValueError("threshold must be nonnegative and finite")
    updated = applied
    if threshold > 0:
        tolerance = min(1e-12, 0.5 * threshold)
        while (
            40 * abs(target - updated) >= threshold - tolerance
            and updated != target
        ):
            next_value = updated + 0.25 * (target - updated)
            updated = target if updated == next_value else next_value
    moves = int(np.ceil(core * 0.40 * abs(applied - updated)))
    return updated, moves


def _get_material_map(populations, boxes):
    """Align dry material IDs, names and densities between two sources.

    Args:
        populations: Two native CPU statistical populations.
        boxes: Their selected fitted box states.

    Returns:
        Ordered material names and one local-to-common column map per source.

    Raises:
        ValueError: A shared ID or name has conflicting physical metadata.
    """
    materials = {}
    names = {}
    for population, box in zip(populations, boxes, strict=True):
        for identifier, name, density in zip(
            box.packet["registry"],
            population.species,
            box.packet["rho"],
            strict=True,
        ):
            binding = (name, float(density))
            if (
                materials.setdefault(int(identifier), binding) != binding
                or names.setdefault(name, int(identifier)) != identifier
            ):
                raise ValueError(
                    "conflicting material registry, name or density"
                )
    identifiers = sorted(materials)
    return (
        tuple(materials[key][0] for key in identifiers),
        tuple(
            np.searchsorted(identifiers, box.packet["registry"])
            for box in boxes
        ),
    )


def _get_shape_inventory(packet):
    """Decode extensive fields once, without drawing physical members.

    Args:
        packet: Validated v3 or v4 statistical packet.

    Returns:
        Dry species kg and liquid kg per subgroup at unit source weight.
    """
    return packet_ops.get_subgroup_inventory(packet)


def _get_count_terms(packet):
    """Bound the terms rounded when detaching each compact subgroup.

    Count each subgroup once for the ledger reduction. Split groups also
    scale endpoints separately before summing them back into a subgroup.
    Fitted ranks can each produce two flanks with two endpoints apiece.
    """
    kind = packet_ops.get_packet_kind(packet)
    groups = len(packet["count"])
    if kind == "fitted":
        return np.full(groups, 1 + 4 * packet["rank_codes"].shape[1], np.int64)
    if kind == "shape":
        endpoints = np.zeros(groups, dtype=np.int64)
        np.add.at(
            endpoints,
            packet["edge_group"],
            np.count_nonzero(packet["node_count"], axis=1),
        )
        return np.where(endpoints > 1, 1 + endpoints, 1)
    return np.ones(groups, dtype=np.int64)


def _get_endpoint_minima(packet, *, exact=False):
    """Bound the smallest positive detached count per unit subgroup weight."""
    if packet_ops.get_packet_kind(packet) != "fitted":
        return packet_ops.get_min_subgroup_unit_counts(packet)
    if exact:
        from particula.particles._statistical.condensation_shape import (
            _get_condensation_shape,
        )

        return packet_ops.get_min_subgroup_unit_counts(
            _get_condensation_shape(packet, max_ranks=None)
        )
    # Use the decoder's multiplication order. Zero-share flanks are omitted.
    # Merging identical ranks or endpoints can only increase this minimum.
    mode = packet["mode"].astype(float)
    share = np.minimum(mode, 1 - mode)
    share[share == 0] = 1
    return (
        packet["count"] * share * (1 / packet["rank_codes"].shape[1]) * (1 / 3)
    )


def _inspect_source_subgroups(sources):
    """Return max subgroups per row and whether any row holds mixed charges."""
    max_source_subgroups = 0
    mixed_charge_rows = False
    for box in sources:
        row_arr = box.packet["row"].astype(np.intp)
        if not len(row_arr):
            continue
        max_source_subgroups = max(
            max_source_subgroups, int(np.bincount(row_arr).max())
        )
        charge_arr = box.packet["charge"].astype(np.int64)
        n_rows_box = len(box.weight)
        c_min = np.full(n_rows_box, np.iinfo(np.int64).max, dtype=np.int64)
        c_max = np.full(n_rows_box, np.iinfo(np.int64).min, dtype=np.int64)
        np.minimum.at(c_min, row_arr, charge_arr)
        np.maximum.at(c_max, row_arr, charge_arr)
        if np.any(c_min != c_max):
            mixed_charge_rows = True
    return max_source_subgroups, mixed_charge_rows


def _get_shared_origin_starts(population, boxes):
    """Reserve fresh subgroup IDs as in a full closed exchange.

    Disjoint sessions can select different boxes of the same frozen network.
    Count all unlabelled groups in physical box order without decoding or
    modifying the unselected packets.
    """
    start = _next_exchange_origin(box.packet for box in population.boxes)
    starts = [0] * population.n_boxes
    for index in sorted(
        range(population.n_boxes), key=population.box_ids.__getitem__
    ):
        packet = population.boxes[index].packet
        starts[index] = start
        if "exchange_origin" not in packet:
            start += len(packet["row"])
            if start > np.iinfo(np.int64).max:
                raise OverflowError(
                    "statistical exchange subgroup IDs exhausted"
                )
    return tuple(starts[index] for index in boxes)


def _reunite_origins(row, charge, origins, edge_group, role, totals):
    """Keep all flanks of a finite parent in one detached subgroup.

    Transport sorts and weights source fragments separately. In a mapped
    receiver they can occupy different rows, but native coagulation applies
    its finite-member correction once per subgroup. Keep first-encounter
    order and compact only rows emptied by reunion.
    """
    _, first, inverse = np.unique(
        origins, return_index=True, return_inverse=True
    )
    if len(first) == len(origins):
        return row, charge, origins, edge_group, role, totals
    if not np.array_equal(charge, charge[first][inverse]):
        raise ValueError(
            "inconsistent charges for a statistical exchange subgroup"
        )
    order = np.argsort(first)
    keep = first[order]
    live, row = np.unique(row[keep], return_inverse=True)
    parent = np.argsort(order)[inverse]
    return (
        row,
        charge[keep],
        origins[keep],
        parent[edge_group],
        role[live],
        np.bincount(parent, weights=totals),
    )


def _floor_scales(source, group, active, totals):
    """Try source and unit scales before searching for a shared weight."""
    tiny = packet_ops.MIN_POSITIVE_COUNT
    # At the weight just below one, two stored tiny endpoints still
    # round to tiny individually, while their sum scales to the preceding
    # float. A peer's own weight may recover its endpoints more accurately.
    seeds = np.unique(np.append(source[source < 1], 1.0))
    candidates = np.unique(
        np.concatenate(
            (seeds, np.nextafter(seeds, 1), np.nextafter(seeds, tiny))
        )
    )
    candidates = candidates[(candidates >= tiny) & (candidates <= 1)][::-1]
    if np.all(source == source[0]):
        # Retain the original representation, including material caches,
        # when the entire row already shares one scale.
        candidates = np.insert(candidates, 0, source[0])
    yield candidates

    live = active.sum(1)
    limit = 2 * int(np.bincount(group, weights=live).max())
    nearby = _nearby_scales(seeds, limit)
    # Keep each vector of candidate weights within 32 KiB. Most weights
    # can be rejected without closing flanks or computing diameter moments.
    width = 4096
    while (batch := np.fromiter(islice(nearby, width), dtype=float)).size:
        yield _feasible_scales(batch, group, live, totals)

    # Scaling normal stored counts by powers of two preserves their
    # significands. Sample one factor of two, refining from 12 to 16 bits
    # by testing only the midpoints missed at the coarser resolution.
    yield _feasible_scales(
        np.linspace(0.5, 1.0, width + 1)[:-1], group, live, totals
    )
    for level in range(4):
        intervals = width << level
        for start in range(0, intervals, width):
            batch = 0.5 + (start + np.arange(width) + 0.5) / (2 * intervals)
            yield _feasible_scales(batch, group, live, totals)


def _nearby_scales(seeds, limit):
    """Search the rounding range of two successive endpoint reductions."""
    tiny = packet_ops.MIN_POSITIVE_COUNT

    # A parent sums its live endpoints both before and after rescaling.
    # Budget one spacing per endpoint per reduction around each scale.
    # Only rows without a usable initial candidate need this wider search.
    lower = np.nextafter(seeds, tiny)
    upper = np.nextafter(seeds[seeds < 1], 1)
    for _ in range(1, limit):
        lower = np.nextafter(lower[lower > tiny], tiny)
        upper = np.nextafter(upper, 1)
        yield from lower[::-1]
        yield from upper[upper < 1]


def _feasible_scales(scales, group, live, totals):
    """Exclude weights that cannot encode a parent or its live endpoints."""
    minimum = _stored_minimum(scales)
    for parent, total in enumerate(totals):
        # Each positive endpoint needs at least this much stored count.
        # Use packet addition order, since multiplying by the number of
        # endpoints can round differently from summing the actual flanks.
        lower = np.zeros_like(scales)
        for ends in live[group == parent]:
            lower += minimum * ends
        with np.errstate(over="ignore", under="ignore"):
            target = total / scales
            keep = (target * scales == total) & (lower <= target)
        scales, minimum = scales[keep], minimum[keep]
        if not len(scales):
            break
    return scales


@np.errstate(under="ignore")
def _stored_minimum(scale):
    """Get the smallest normal stored count that stays normal at scale."""
    tiny = packet_ops.MIN_POSITIVE_COUNT
    minimum = np.maximum(tiny, tiny / scale)
    previous = np.nextafter(minimum, tiny)
    return np.where(
        previous * scale >= tiny,
        previous,
        np.where(
            minimum * scale < tiny, np.nextafter(minimum, np.inf), minimum
        ),
    )


def _close_floor_counts(group, trial, target, scale):
    """Reserve enough of the stored count for every live physical endpoint."""
    from particula.particles._statistical.condensation_shape import (
        _close_subgroup_counts,
        _split_corrected_flanks,
    )

    minimum = float(_stored_minimum(scale))
    original = trial.copy()
    # A trial weight must fit the independently scaled flank sums before
    # correction. Refinement of a known parent can instead absorb rounding
    # in its newly allocated subdivisions.
    overflow = _close_subgroup_counts(group, trial, target, defer_overflow=True)
    if overflow.any():
        raise FloatingPointError("trial flank sum exceeds float64")
    unsafe = ((original > 0) & (trial < minimum)).any(1)
    for parent in np.unique(group[unsafe]):
        edges = group == parent
        pair = original[edges]
        pair[(pair > 0) & (pair < minimum)] = minimum
        floor = minimum * np.count_nonzero(pair, axis=1)
        # Sum in packet order. Subtracting rounded flanks backwards alone
        # can leave the leading flanks below their minimum feasible sum.
        prefix = np.cumsum(floor)
        required = target[parent]
        if prefix[-1] > required:
            continue
        flank = pair.sum(1)
        corrected = flank.copy()
        for i in range(len(pair) - 1, 0, -1):
            before = max(required - flank[i], prefix[i - 1])
            if before + flank[i] != required:
                corrected[i] = max(floor[i], required - before)
            required = before
        corrected[0] = required
        _split_corrected_flanks(pair, flank, corrected, minimum)
        trial[edges] = pair


def _get_floor_row(stored, group, totals, source, mass, density):
    """Choose a common count scale for a row at a float64 limit."""
    with np.errstate(under="ignore"):
        original = stored * source[:, None]
    active = stored > 0
    packet = dict(
        row=np.zeros(len(totals), dtype=int),
        edge_group=group,
        node_mass=mass,
        rho=density,
    )
    batches = _floor_scales(source, group, active, totals)
    for index, candidates in enumerate(batches):
        fallback = None
        for value in candidates:
            trial = _try_floor_scale(
                packet, stored, original, source, active, totals, value
            )
            if trial is None:
                continue
            # Prefer exact endpoints among the initial scales. Stop the
            # wider search once a scale passes all physical checks.
            with np.errstate(under="ignore"):
                if index or np.array_equal(trial * value, original):
                    return trial, value
            if fallback is None:
                fallback = trial, value
        if fallback is not None:
            return fallback
    raise ValueError("cannot preserve detached row endpoint counts")


def _try_floor_scale(packet, stored, original, source, active, totals, value):
    """Check the candidate against physical endpoints and packet caches."""
    from particula.particles._statistical.condensation_shape import (
        _populate_shape_caches,
    )

    tiny = packet_ops.MIN_POSITIVE_COUNT
    with np.errstate(over="ignore", under="ignore"):
        target = totals / value
        trial = original / value
        if not np.isfinite(trial).all() or not np.array_equal(
            target * value, totals
        ):
            return None
    # Avoid a multiply/divide round trip for flanks at their own scale.
    same = source == value
    trial[same] = stored[same]
    # A finite target can still have an overflowing sum of independently
    # rounded endpoints or flanks. Discard only this trial in that case.
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            _close_floor_counts(packet["edge_group"], trial, target, value)
            recovered = trial * value
    except FloatingPointError:
        return None
    if np.any(trial[active] < tiny) or np.any(recovered[active] < tiny):
        return None
    # A small scale can overflow even the diameter moment of a row
    # with finite dry and water inventories. Test the actual caches.
    packet["node_count"] = trial
    with np.errstate(over="ignore", invalid="ignore"):
        _populate_shape_caches(packet)
    with np.errstate(over="ignore", under="ignore"):
        # Population and row quadrature sum stored subgroup counts before
        # applying the weight. Finite individual counts are insufficient.
        row_count = np.bincount(packet["row"], weights=packet["count"])[0]
        if not np.isfinite(row_count) or not np.isfinite(row_count * value):
            return None
        if not np.array_equal(packet["count"] * value, totals):
            return None
    if not all(
        np.isfinite(packet[key]).all() for key in ("total", "water", "target")
    ):
        return None
    return trial


def _detach_counts(stored, group, totals, weights, rows, size, mass, density):
    """Fold in ledger weights while retaining a valid scale at count limits.

    Each flank has its source weight. Totals and storage scales belong to
    the final parents and rows, including any reunited fragments.
    """
    from particula.particles._statistical.condensation_shape import (
        _close_subgroup_counts,
    )

    scale = np.ones(size)
    with np.errstate(under="ignore"):
        counts = stored * weights[:, None]
        overflow = _close_subgroup_counts(
            group, counts, totals, defer_overflow=True
        )
    # Even finite unit-weight parents can overflow in reader order.
    row_counts = np.bincount(rows, weights=totals, minlength=size)
    overflow |= ~np.isfinite(row_counts[rows])
    # Separately rounded endpoints can both equal tiny even when the
    # weighted parent is one spacing below 2*tiny. A unit scale cannot
    # encode that total without making an active endpoint subnormal.
    tiny = packet_ops.MIN_POSITIVE_COUNT
    unsafe = overflow[group] | ((stored > 0) & (counts <= tiny)).any(1)
    if not unsafe.any():
        return counts, scale

    edge_rows = rows[group]
    for index in np.unique(edge_rows[unsafe]):
        edges = edge_rows == index
        source = weights[edges]
        parents, local = np.unique(group[edges], return_inverse=True)
        expected = totals[parents]
        counts[edges], scale[index] = _get_floor_row(
            stored[edges], local, expected, source, mass[edges], density
        )
    return counts, scale


class StatisticalParticleTransport:
    """Direct CPU transport over one or two owned statistical populations.

    Construct through from_populations. Stable catalog indices identify source
    subgroups. Only their parcel multiplicities and statistical row boundaries
    change. A core or buffer slot holds a bounded mixture of these subgroups.
    Input populations remain independently usable. Session species order is
    ascending stable material ID. Volume is the original air volume in m³.
    """

    @classmethod
    def from_populations(
        cls,
        first,
        second=None,
        *,
        boxes=None,
        diameter_ratio=1.10,
        subgroups_per_row=None,
    ):
        """Start transport from one or two boxes of fitted CPU particles.

        Pass the same population twice with distinct box indices to retain
        shared finite-population origins. Separate populations have independent
        origins even when their local identifiers coincide. If transport
        splits a parent between those independent inputs, the resulting
        identifiers are local to the pair.

        Args:
            first: Native statistical population supplying parcel zero.
            second: Optional second population for parcel exchange.
            boxes: Source box indices in parcel order. Defaults to zero.
            diameter_ratio: Maximum joint representative dry diameter ratio
                for a newly mapped or merged row.
            subgroups_per_row: Compact subgroup limit in a newly formed row.
                Defaults to ``max(8, max_source_subgroups_per_row)`` so
                multi-charge rows are admitted without truncation.

        Returns:
            Independent session owning a copy of each source calibration.

        Raises:
            ValueError: Invalid source, material binding or layout control,
                or a fitted endpoint count would underflow on detachment.
            OverflowError: The shared network has exhausted subgroup IDs.
        """
        if (
            isinstance(diameter_ratio, (bool, np.bool_))
            or not isinstance(diameter_ratio, Real)
            or not np.isfinite(diameter_ratio)
            or diameter_ratio < 1
            or (
                subgroups_per_row is not None
                and (
                    isinstance(subgroups_per_row, bool)
                    or not isinstance(subgroups_per_row, Integral)
                    or subgroups_per_row < 4
                )
            )
        ):
            raise ValueError(
                "require diameter ratio >= 1 and at least four subgroups"
            )
        populations = (first,) if second is None else (first, second)
        boxes = (0,) * len(populations) if boxes is None else boxes
        if len(boxes) != len(populations) or any(
            not isinstance(population, StatisticalParticleData)
            for population in populations
        ):
            raise ValueError(
                "supply one valid box index per fitted CPU population"
            )
        for population, index in zip(populations, boxes, strict=True):
            population.validate_representation()
            if type(index) is not int or not 0 <= index < population.n_boxes:
                raise ValueError("invalid source box index")
        if (
            second is not None
            and first.boxes[boxes[0]] is second.boxes[boxes[1]]
        ):
            raise ValueError("a physical box cannot exchange with itself")
        session = cls()
        session._sources = tuple(
            deepcopy(population.boxes[index])
            for population, index in zip(populations, boxes, strict=True)
        )
        max_source_subgroups, mixed_charge_rows = _inspect_source_subgroups(
            session._sources
        )
        if subgroups_per_row is None:
            effective_limit = max(8, max_source_subgroups)
        else:
            effective_limit = int(subgroups_per_row)
            if effective_limit < max_source_subgroups:
                raise ValueError(
                    f"subgroups_per_row ({effective_limit}) is below source "
                    f"row occupancy ({max_source_subgroups})"
                )
        session._group_charges_in_rows = mixed_charge_rows
        session.species, session._columns = _get_material_map(
            populations, session._sources
        )
        session.volume = np.array(
            [
                population.volume[index]
                for population, index in zip(populations, boxes, strict=True)
            ]
        )
        session._core = tuple(population.capacity for population in populations)
        session._capacity = tuple(
            population.capacity + population.buffer_capacity
            for population in populations
        )
        session._ratio = float(diameter_ratio)
        session._limit = effective_limit
        session._source_species = tuple(
            population.species for population in populations
        )
        session._box_ids = tuple(
            population.box_ids[index]
            for population, index in zip(populations, boxes, strict=True)
        )
        # Only boxes selected from one population share an ID space.
        session._shared_origin_starts = (
            _get_shared_origin_starts(first, boxes) if first is second else None
        )
        session._initialize_catalog()
        session._applied = np.array(
            [
                (
                    session._sources[parcel].allocation[0]
                    if session._sources[parcel].packet.get("controller", False)
                    else session._get_cloud_target(parcel)
                )
                for parcel in range(len(populations))
            ]
        )
        return session

    def _initialize_catalog(self):
        """Index the owned source subgroups and initialize parcel ledgers."""
        counts, chemistry, liquids, charges, diameters = [], [], [], [], []
        origins, source_rows, source_weights, row_sizes = [], [], [], []
        roles, dry_volumes, min_unit_counts = [], [], []
        for parcel, (box, columns) in enumerate(
            zip(self._sources, self._columns, strict=True)
        ):
            packet = box.packet
            masses, water = _get_shape_inventory(packet)
            dry_volumes.append(masses @ (1 / packet["rho"]))
            aligned = np.zeros((len(masses), len(self.species)))
            aligned[:, columns] = masses
            chemistry.append(aligned)
            liquids.append(water)
            count = packet["count"].astype(float)
            counts.append(count)
            min_unit_counts.append(_get_endpoint_minima(packet))
            charges.append(packet["charge"].astype(np.int64))
            diameters.append(packet["target"])
            row = packet["row"].astype(np.intp)
            origins.append(np.full(len(row), parcel))
            source_rows.append(row)
            roles.append(box.role[row])
            source_weights.append(box.weight[row])
            row_sizes.append(
                np.divide(
                    np.bincount(row, weights=count * packet["target"]),
                    np.bincount(row, weights=count),
                )[row]
            )
        origin, row = np.concatenate(origins), np.concatenate(source_rows)
        # Source rows stay contiguous. Sources with identical sort keys use
        # parcel position, row index and original subgroup order as tie breaks.
        self._order = np.lexsort(
            (
                np.arange(len(row)),
                row,
                origin,
                np.concatenate(row_sizes),
                np.concatenate(roles) != 0,
            )
        )
        self._original_roles = np.concatenate(roles)[self._order]
        self._relabeled = [False] * len(self._sources)
        origin, row = origin[self._order], row[self._order]
        self._counts = np.concatenate(counts)[self._order]
        self._count_terms = np.concatenate(
            [_get_count_terms(box.packet) for box in self._sources]
        )[self._order]
        self._min_unit_counts = np.concatenate(min_unit_counts)[self._order]
        self._masses = np.concatenate(chemistry)[self._order]
        self._water = np.concatenate(liquids)[self._order]
        self._charge = np.concatenate(charges)[self._order]
        self._diameter = np.concatenate(diameters)[self._order]
        wet_volume = (
            np.concatenate(dry_volumes)[self._order] + self._water / 1000
        ) / self._counts
        wet_tier = np.digitize(
            wet_volume, np.pi / 6 * np.array([2e-6, 1e-4]) ** 3
        ) * (self._water > 0)
        self._cloud = wet_tier > 0
        class_columns = (
            (wet_tier, self._masses.argmax(axis=1))
            if self._group_charges_in_rows
            else (self._charge, wet_tier, self._masses.argmax(axis=1))
        )
        self._classes = np.unique(
            np.column_stack(class_columns),
            axis=0,
            return_inverse=True,
        )[1].astype(np.int32)
        self._initial_order = np.arange(len(row), dtype=np.int32)
        self._receive_order = np.lexsort(
            (self._initial_order, self._diameter, self._classes)
        ).astype(np.int32)
        self._mapped = [False] * len(self._sources)
        self._weights = np.zeros((len(self._sources), len(row)))
        self._starts = np.zeros_like(self._weights, dtype=bool)
        for parcel in range(len(self._sources)):
            indices = np.flatnonzero(origin == parcel)
            self._weights[parcel, indices] = np.concatenate(source_weights)[
                self._order
            ][indices]
            if len(indices):
                self._starts[parcel, indices] = np.r_[
                    True, np.diff(row[indices]) != 0
                ]
        if self._endpoints_underflow(self._weights):
            raise ValueError("initial fitted endpoint counts underflow float64")

    def _exact_endpoint_minima(self):
        """Resolve coincident ranks and point flanks only near underflow."""
        return np.concatenate(
            [
                _get_endpoint_minima(box.packet, exact=True)
                for box in self._sources
            ]
        )[self._order]

    def _endpoints_underflow(self, *ledgers):
        """Check both proposed parcels with at most one full rank decode."""

        def below_floor(minima):
            """Ignore inactive subgroups but catch products rounded to zero."""
            return any(
                np.any(
                    (weights > 0)
                    & (weights * minima < packet_ops.MIN_POSITIVE_COUNT)
                )
                for weights in ledgers
            )

        with np.errstate(under="ignore", over="ignore"):
            return below_floor(self._min_unit_counts) and below_floor(
                self._exact_endpoint_minima()
            )

    def _check_parcel(self, parcel):
        """Validate a session-local parcel index before staging a transaction.

        Args:
            parcel: Zero or one, in construction order.

        Raises:
            ValueError: The index does not identify either parcel.
        """
        if type(parcel) is not int or not 0 <= parcel < len(self._sources):
            raise ValueError("parcel index is outside the transport session")

    def _check_exchange(self, donor):
        """Validate the donor and require two distinct physical parcels.

        Args:
            donor: Session-local index of the sending parcel.

        Raises:
            ValueError: The donor or the pair configuration is invalid.
        """
        self._check_parcel(donor)
        if len(self._sources) != 2:
            raise ValueError("exchange requires two parcels")

    def get_inventory(self, parcel):
        """Get the physical inventory of every core and buffered subgroup once.

        Args:
            parcel: Session-local parcel index.

        Returns:
            Represented number, dry species masses (kg), water (kg), net charge
            in elementary charges and number density (m⁻³).
        """
        self._check_parcel(parcel)
        weight = self._weights[parcel]
        number = weight @ self._counts
        return dict(
            number=number,
            species_mass=weight @ self._masses,
            water=weight @ self._water,
            charge=weight @ (self._counts * self._charge),
            number_density=number / self.volume[parcel],
        )

    def get_row_members(self, parcel):
        """Inspect stable source subgroup IDs in each live statistical row.

        Args:
            parcel: Session-local parcel index.

        Returns:
            Detached arrays of catalog indices in core then overflow row order.
        """
        self._check_parcel(parcel)
        order = (
            self._receive_order if self._mapped[parcel] else self._initial_order
        )
        return [
            order[row]
            for row in _get_rows(
                self._weights[parcel, order] > 0, self._starts[parcel, order]
            )
        ]

    def _get_transport_origins(self):
        """Return finite-parent IDs in concatenated source subgroup order."""
        if len(self._sources) == 1:
            return self._sources[0].packet.get("exchange_origin")
        starts = self._shared_origin_starts
        # Only a split parent ties two independent inputs together. Without
        # one, let the destination network assign its own disjoint IDs.
        if starts is None and not np.any(
            (self._weights[0] > 0) & (self._weights[1] > 0)
        ):
            return None
        start = 0
        origins = [None, None]
        for index in sorted(range(2), key=self._box_ids.__getitem__):
            packet = self._sources[index].packet
            if starts is not None:
                if "exchange_origin" in packet:
                    origins[index] = packet["exchange_origin"]
                    continue
                start = starts[index]
            end = start + len(packet["row"])
            origins[index] = np.arange(start, end, dtype=np.int64)
            start = end
        return np.concatenate(origins)

    def to_statistical_particles(self, parcel):
        """Detach one live parcel for native condensation and future transport.

        Args:
            parcel: Session-local index in construction order.

        Returns:
            Independently owned single-box StatisticalParticleData with the
            physical multiplicities and current allocation. Fragments of
            one parent share a subgroup in its first live row, retaining
            their separate flanks. Empty rows are omitted. Material columns
            use the common stable registry order. Near float64 count limits,
            rows may have non-unit weights. Use `population` to read the
            physical row counts.

        Raises:
            ValueError: The bounded search finds no common row weight that
                preserves parent counts and keeps live endpoints normal.
        """
        from particula.particles._statistical.condensation_shape import (
            _get_condensation_shape,
            _get_shape_packet,
            _pack_draw_budgets,
        )
        from particula.particles.statistical_particle_data import (
            StatisticalParticleBox,
        )

        rows = self.get_row_members(parcel)
        member = np.concatenate(rows) if rows else np.empty(0, dtype=int)
        group_index = np.full(len(self._order), -1, dtype=int)
        group_index[self._order[member]] = np.arange(len(member))
        row = np.repeat(
            np.arange(len(rows)), [len(group) for group in rows]
        ).astype(int)
        species_count = len(self.species)
        density = np.empty(species_count)
        registry = np.empty(species_count, dtype=np.int64)
        groups, masses, counts, draws, resolutions = [], [], [], [], []
        offset = 0
        for source, columns in zip(self._sources, self._columns, strict=True):
            # Averaging ranks here would erase composition before any process
            # can choose its own quadrature.
            packet = _get_condensation_shape(source.packet, max_ranks=None)
            density[columns], registry[columns] = (
                packet["rho"],
                packet["registry"],
            )
            selected = group_index[offset + packet["edge_group"]]
            offset += len(packet["row"])
            keep = selected >= 0
            groups.append(selected[keep])
            values = np.zeros((keep.sum(), 2, species_count + 1))
            values[:, :, columns] = packet["node_mass"][keep, :, :-1]
            values[:, :, -1] = packet["node_mass"][keep, :, -1]
            masses.append(values)
            counts.append(packet["node_count"][keep])
            draws.append(packet["draws"][keep])
            resolutions.append(packet["resolution"][keep])
        edge_group = np.concatenate(groups)
        weights = self._weights[parcel, member]
        # A product can signal underflow even when it rounds to the
        # smallest normal count. Detachment checks the rounded counts.
        with np.errstate(under="ignore"):
            totals = self._counts[member] * weights
        edge_weights = weights[edge_group]
        charge = self._charge[member]
        role = self._get_row_roles(parcel, rows)
        origins = self._get_transport_origins()
        if origins is not None:
            origins = origins[self._order[member]]
        if self._shared_origin_starts is not None and self._mapped[parcel]:
            row, charge, origins, edge_group, role, totals = _reunite_origins(
                row, charge, origins, edge_group, role, totals
            )
        # A second fragment adds to a nonzero prefix. Close the endpoints
        # in the same parent groups that the detached packet will sum.
        node_mass = np.concatenate(masses)
        node_count, scale = _detach_counts(
            np.concatenate(counts),
            edge_group,
            totals,
            edge_weights,
            row,
            len(role),
            node_mass,
            density,
        )
        packet = _get_shape_packet(
            registry,
            density,
            row,
            charge,
            edge_group,
            node_mass,
            node_count,
            # Even an empty uint64 selection promotes signed draws to float.
            np.concatenate(draws)
            if np.result_type(*draws).kind in "iu"
            else _pack_draw_budgets([int(n) for part in draws for n in part]),
            resolution=np.concatenate(resolutions),
            controller=True,
            exchange_origin=origins,
        )
        box = StatisticalParticleBox.from_packet(packet, weight=scale)
        box.role = role
        source_box = self._sources[parcel]
        if not self._relabeled[parcel] and len(member):
            offset = sum(
                len(source.packet["count"]) for source in self._sources[:parcel]
            )
            original_group = (
                self._order[[members[0] for members in rows]] - offset
            )
            box.row_ids = source_box.row_ids[
                source_box.packet["row"][original_group]
            ].copy()
        box.window, box.diameter_gain = (
            source_box.window,
            source_box.diameter_gain,
        )
        box.rng, box.clock = source_box.rng.copy(), source_box.clock
        box.allocation = source_box.allocation.copy()
        box.allocation[0] = self._applied[parcel]
        return StatisticalParticleData(
            (box,),
            self.species,
            self.volume[[parcel]],
            self._core[parcel],
            self._capacity[parcel] - self._core[parcel],
            (self._box_ids[parcel],),
        )

    def _get_row_roles(self, parcel, members):
        """Read roles without recomputing all weighted inventories."""
        roles = np.array(
            [self._original_roles[row[0]] for row in members], dtype=np.uint8
        )
        if self._relabeled[parcel]:
            roles[:] = 0
            roles[self._core[parcel] :] = 3
        return roles

    def get_row_inventories(self, parcel):
        """Read extensive counts, masses and charges for the current live rows.

        Args:
            parcel: Session-local parcel index.

        Returns:
            Arrays in get_row_members order. Number and charge (elementary
            charges) have one entry per row, water is in kg, and species_mass
            has shape (rows, dry species) in session material order. Role codes
            follow StatisticalParticleBox. Directly rebuilt overflow rows have
            incoming role 3.
        """
        members = self.get_row_members(parcel)
        weights = self._weights[parcel]
        row_count = len(members)
        return dict(
            role=self._get_row_roles(parcel, members),
            number=np.array(
                [weights[row] @ self._counts[row] for row in members]
            ),
            charge=np.array(
                [
                    weights[row] @ (self._counts[row] * self._charge[row])
                    for row in members
                ]
            ),
            water=np.array(
                [weights[row] @ self._water[row] for row in members]
            ),
            species_mass=np.array(
                [weights[row] @ self._masses[row] for row in members]
            ).reshape(row_count, len(self.species)),
        )

    def get_distributions(self, parcel, diameter, fraction):
        """Integrate original conditional shapes at the current multiplicities.

        Args:
            parcel: Session-local parcel index.
            diameter: Ordered nonnegative dry diameter thresholds (m).
            fraction: Ordered dry species mass-fraction thresholds in [0, 1].

        Returns:
            Cumulative number and dry kg by diameter, and kg of each dry
            species by diameter and by its own mass fraction. Keys number and
            dry_mass have one value per diameter. Keys species_by_size and
            species_by_fraction have one row per material in session order.
            All cutoffs are inclusive. Values are extensive.

        Raises:
            ValueError: The parcel index or cutoff grids are invalid.
        """
        self._check_parcel(parcel)
        diameter, fraction = (
            np.asarray(grid, dtype=float) for grid in (diameter, fraction)
        )
        if (
            any(
                grid.ndim != 1
                or not np.isfinite(grid).all()
                or np.any(np.diff(grid) < 0)
                for grid in (diameter, fraction)
            )
            or np.any(diameter < 0)
            or np.any((fraction < 0) | (fraction > 1))
        ):
            raise ValueError("invalid diameter or fraction grid")
        number = np.zeros(len(diameter))
        dry_mass = np.zeros(len(diameter))
        size = np.zeros((len(self.species), len(diameter)))
        composition = np.zeros((len(self.species), len(fraction)))
        original_weights = np.empty_like(self._weights[parcel])
        original_weights[self._order] = self._weights[parcel]
        offset = 0
        for box, columns in zip(self._sources, self._columns, strict=True):
            packet = box.packet
            length = len(packet["count"])
            weights = original_weights[offset : offset + length]
            offset += length
            if not weights.any():
                continue
            curves = packet_ops.get_packet_distributions(
                packet, diameter, fraction, subgroup_weights=weights
            )
            number += curves["number"]
            dry_mass += curves["dry_mass"]
            size[columns] += curves["species_by_size"]
            composition[columns] += curves["species_by_fraction"]
        return dict(
            number=number,
            dry_mass=dry_mass,
            species_by_size=size,
            species_by_fraction=composition,
        )

    def _get_priority(self, weights, applied):
        """Calculate allocation priority at candidate subgroup weights.

        Args:
            weights: Physical source weight per catalog subgroup.
            applied: Allocation fraction in [0, 1].

        Returns:
            One normalized priority per catalog subgroup.
        """
        return _get_priorities(
            weights * self._counts,
            weights[:, None] * self._masses,
            weights * self._water,
            applied,
        )

    def _receiver_in_range(self, arriving, volume):
        """Check both the inventory reduction and detached count ordering."""
        with np.errstate(over="ignore", under="ignore"):
            number = (arriving * self._counts).sum()
            density = number / volume
        limit = np.finfo(float).max
        if number <= limit / 2 and density <= limit / 2:
            return True
        terms = self._count_terms[arriving > 0].sum()
        if terms > 2:
            limit *= 1 - (terms - 1) * np.finfo(float).eps
        elif terms == 2 and np.any(
            (arriving > 0) & (arriving != 1) & (self._counts != 1)
        ):
            # A fused multiply-add can differ from the detached sum by
            # one float64 step. Division by a sub-unit volume can
            # magnify that difference to two steps at the ceiling.
            steps = 2 if volume < 1 else 1
            limit *= 1 - steps * (np.finfo(float).eps / 2)
        return number <= limit and density <= limit

    def exchange(self, donor, fraction):
        """Transfer an extensive fraction of each donor subgroup atomically.

        Args:
            donor: Sending parcel index; the other parcel receives the transfer.
            fraction: Fraction of physical multiplicity in [0, 1].

        Raises:
            ValueError: Invalid parcel or fraction.
            OverflowError: The receiving capacity or float64 range is exhausted.
        """
        self._check_exchange(donor)
        fraction = _get_unit_interval(fraction, "transfer fraction")
        if fraction == 0 or not self._weights[donor].any():
            return
        receiver = 1 - donor
        original = self._weights[donor]
        with np.errstate(over="ignore", under="ignore"):
            transfer = original * fraction
            remaining = original - transfer
            arriving = self._weights[receiver] + transfer
        if (
            not np.isfinite(arriving).all()
            or not self._receiver_in_range(arriving, self.volume[receiver])
            or np.any(
                (original > 0)
                & (
                    (remaining == original)
                    | (arriving == self._weights[receiver])
                    | (transfer < packet_ops.MIN_POSITIVE_COUNT)
                )
            )
            or (
                fraction < 1
                and np.any(
                    (original > 0) & (remaining < packet_ops.MIN_POSITIVE_COUNT)
                )
            )
            or self._endpoints_underflow(arriving, remaining)
        ):
            raise OverflowError(
                "transfer exceeds float64 multiplicity resolution"
            )
        if np.any((transfer > 0) & (self._weights[receiver] == 0)):
            order = self._receive_order
            active = arriving[order] > 0
            starts = _get_mandatory_starts(
                active,
                self._classes[order],
                self._diameter[order],
                self._ratio,
                self._limit,
            )
            occupied = int(starts.sum())
            if occupied > self._capacity[receiver]:
                raise OverflowError(
                    "receiving statistical row capacity exhausted"
                )
            priority = self._get_priority(arriving, self._applied[receiver])[
                order
            ]
            for _ in range(self._core[receiver] - occupied):
                if not _move_boundary(
                    _get_rows(active, starts),
                    starts,
                    priority,
                    self._classes[order],
                    self._diameter[order],
                    self._ratio,
                    self._limit,
                    self._core[receiver],
                ):
                    break
            self._starts[receiver, order] = starts
            self._mapped[receiver] = True
            self._relabeled[receiver] = True
        self._weights[donor] = remaining
        self._weights[receiver] = arriving
        if fraction == 1:
            self._starts[donor] = False
        record("particle.statistical.exchange.parcel")

    def _get_cloud_target(self, parcel):
        """Get the cloud allocation from wet subgroup counts.

        Args:
            parcel: Validated session-local parcel index.

        Returns:
            Cloud allocation in [0, 1] from the wet representative diameter.
        """
        counts = self._weights[parcel] * self._counts
        cloud_fraction = (
            counts[self._cloud].sum() / counts.sum() if counts.any() else 0.0
        )
        scaled = min(1.0, cloud_fraction / 0.08)
        return scaled**2 * (3 - 2 * scaled)

    def regroup(self, parcel, *, threshold=40.0, target=None):
        """Check the allocation gap and move feasible boundaries directly.

        Args:
            parcel: Session-local parcel index.
            threshold: Trigger in points, 40 times the absolute allocation
                fraction change. Zero disables this check.
            target: Optional explicit allocation in [0, 1]. By default use
                the cubic smoothstep of the wet cloud number fraction / 0.08.

        Returns:
            Allocation gaps in points and requested and actual move counts.
        """
        self._check_parcel(parcel)
        weights = self._weights[parcel]
        if target is None:
            target = self._get_cloud_target(parcel)
        target = _get_unit_interval(target, "allocation target")
        applied = self._applied[parcel]
        updated, requested = _get_allocation_update(
            applied, target, threshold, self._core[parcel]
        )
        priority = self._get_priority(weights, updated) if requested else None
        moved = 0
        order = (
            self._receive_order if self._mapped[parcel] else self._initial_order
        )
        starts = self._starts[parcel, order].copy()
        for _ in range(requested):
            if not _move_boundary(
                _get_rows(weights[order] > 0, starts),
                starts,
                priority[order],
                self._classes[order],
                self._diameter[order],
                self._ratio,
                self._limit,
                self._core[parcel],
            ):
                break
            moved += 1
        self._applied[parcel] = updated
        self._starts[parcel, order] = starts
        self._relabeled[parcel] |= bool(moved)
        return RegroupResult(
            40 * abs(target - applied),
            40 * abs(target - updated),
            requested,
            moved,
        )
