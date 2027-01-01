"""Conservative exchange of fitted statistical shapes between fixed boxes."""

from copy import deepcopy
from dataclasses import dataclass, replace
from fractions import Fraction
from math import fsum
from numbers import Real

import numpy as np

from particula._citation_guard import seen_marks
from particula._cpu_batch import duration
from particula.particles._distribution_citations import record
from particula.particles._statistical.condensation_shape import (
    _get_condensation_shape,
    _get_shape_packet,
    _pack_draw_budgets,
)


@dataclass(frozen=True)
class StatisticalExchange:
    """Simultaneous, closed transport of aerosols and optional free ions.

    Attributes:
        edges: Directed (donor ID, receiver ID, fractional rate in 1/s)
            triples. One explicit step transfers rate times duration of the
            initial physical count. The sum leaving a donor cannot exceed
            one. Gas, air volume and thermodynamic forcing remain local.
    """

    edges: tuple[tuple[int, int, float], ...]

    def matrix(self, box_ids, time_step):
        """Return receiver-by-donor fractions for a single synchronous step.

        Args:
            box_ids: Stable physical IDs in local storage order.
            time_step: Nonnegative interval in seconds.

        Returns:
            Column-stochastic transfer matrix including retained material.
        """
        step = duration(time_step, 1)
        positions = {key: index for index, key in enumerate(box_ids)}
        if type(self.edges) is not tuple or len(positions) != len(box_ids):
            raise ValueError("expected immutable edges and distinct box IDs")
        transfer = np.zeros((len(positions), len(positions)))
        for edge in self.edges:
            if type(edge) is not tuple or len(edge) != 3:
                raise ValueError("expected donor, receiver and rate")
            source, target, rate = edge
            if (
                type(source) is not int
                or type(target) is not int
                or source not in positions
                or target not in positions
                or source == target
                or isinstance(rate, bool)
                or not isinstance(rate, Real)
                or not np.isfinite(rate)
                or rate < 0
            ):
                raise ValueError("invalid statistical transfer edge")
            transfer[positions[target], positions[source]] += float(rate) * step
        outgoing = transfer.sum(axis=0)
        if np.any(outgoing > 1):
            raise ValueError("statistical exchange would overdraw a donor")
        np.fill_diagonal(transfer, 1 - outgoing)
        return transfer

    def apply(self, particles, time_step, ions=None):
        """Commit all destination boxes only after successful reconstruction.

        Args:
            particles: Statistical population with a common registry.
            time_step: Transfer interval in seconds. Physics owns the clock.
            ions: Optional free and neutral pools bound to these boxes.

        Returns:
            Detached updated ion inventory or None. Attached material travels
            only as part of the fitted shapes.
        """
        particles.validate_representation()
        transfer = self.matrix(particles.box_ids, time_step)
        if ions is not None:
            ions.validate(particles)
            ions = replace(ions, counts=transfer @ ions.counts)
            ions.validate(particles)
        if not np.array_equal(transfer, np.eye(particles.n_boxes)):
            candidate = mix_statistical_particles(particles, transfer)
            sources = particles.boxes
            particles.boxes = candidate.boxes
            if seen_marks() is not None and any(
                box.weight.size and (column[:i].any() or column[i + 1 :].any())
                for i, (box, column) in enumerate(
                    zip(sources, transfer.T, strict=True)
                )
            ):
                record("particle.statistical.exchange.network")
        return ions


def mix_statistical_particles(particles, transfer):
    """Rebuild detached receivers from physical fractions of frozen sources.

    Args:
        particles: Original statistical source population.
        transfer: Nonnegative receiver-by-source fractions, one column per
            original box. May represent several consecutive transfer steps.

    Returns:
        Detached boxes with the same capacities, clocks and physical IDs.
    """
    if (
        transfer.shape != (particles.n_boxes, particles.n_boxes)
        or not np.isfinite(transfer).all()
        or np.any(transfer < 0)
        or not np.allclose(transfer.sum(0), 1, rtol=1e-12, atol=0)
    ):
        raise ValueError("invalid statistical transfer weights")
    packets = _get_exchange_packets(particles)
    result = particles.copy()
    result.boxes = tuple(
        _receiver(particles, packets, index, weights)
        for index, weights in enumerate(transfer)
    )
    result.validate_representation()
    return result


def _next_exchange_origin(packets):
    """Return the first unused subgroup ID above the live network range."""
    return 1 + max(
        (
            int(packet["exchange_origin"].max())
            for packet in packets
            if "exchange_origin" in packet and len(packet["row"])
        ),
        default=-1,
    )


def _get_exchange_packets(particles):
    """Assign distinct network-local keys to newly fitted donor subgroups.

    Surviving fractions keep their key through subsequent transfers and
    checkpoints. Otherwise a bidirectional split doubles the number of
    stored copies on every step. Fresh fits receive new keys.
    """
    packets = tuple(
        _get_condensation_shape(box.packet, max_ranks=None).copy()
        for box in particles.boxes
    )
    next_origin = _next_exchange_origin(packets)
    for index in sorted(range(len(packets)), key=particles.box_ids.__getitem__):
        packet = packets[index]
        if "exchange_origin" not in packet:
            end = next_origin + len(packet["row"])
            if end > np.iinfo(np.int64).max:
                raise OverflowError(
                    "statistical exchange subgroup IDs exhausted"
                )
            packet["exchange_origin"] = np.arange(
                next_origin, end, dtype=np.int64
            )
            next_origin = end
    return packets


def _get_rebuilt_origins(template, index, source_groups):
    """Retain surviving origins and allocate disjoint IDs for new products.

    Args:
        template: Frozen population before the operator advanced any box.
        index: Box position in the template.
        source_groups: Original subgroup index per output group. Indices
            beyond the original groups identify newly appended products.

    Returns:
        Network-wide IDs in output order, or None for a box that has never
        participated in exchange. Its first transfer assigns its IDs.
    """
    original = template.boxes[index].packet.get("exchange_origin")
    if original is None:
        return None
    surviving = source_groups < len(original)
    if surviving.all():
        return original[source_groups]
    origins = np.empty(len(source_groups), dtype=np.int64)
    origins[surviving] = original[source_groups[surviving]]
    # All boxes rebuild independently from the same frozen network. Interleave
    # their new IDs so simultaneous daughters cannot reuse each other's IDs.
    start = _next_exchange_origin(box.packet for box in template.boxes) + index
    size = int(np.count_nonzero(~surviving))
    if start + (size - 1) * template.n_boxes >= np.iinfo(np.int64).max:
        raise OverflowError("statistical exchange subgroup IDs exhausted")
    origins[~surviving] = (
        start + np.arange(size, dtype=np.int64) * template.n_boxes
    )
    return origins


def _group_products(keys, wet_mass, counts):
    """Map flanks to products in encounter order before assigning buffer rows.

    Args:
        keys: One donor-scoped subgroup identifier per flank.
        wet_mass: Total wet mass per flank in kg.
        counts: Physical particle count per flank.

    Returns:
        First flank per product, product index per flank and mean wet mass
        per member of each product in kg.
    """
    _, first, inverse = np.unique(
        keys, axis=0, return_index=True, return_inverse=True
    )
    order = np.argsort(first)
    products = np.argsort(order)[inverse.ravel()]
    centers = np.bincount(products, weights=wet_mass) / np.bincount(
        products, weights=counts
    )
    return first[order], products, centers


def _physical_count_sums(keys, totals, size):
    """Sum the represented flank counts independently of packet order."""
    parts: dict[int, list[float]] = {}
    for row, total in zip(keys, totals, strict=True):
        parts.setdefault(row, []).append(total)
    population = np.zeros(size)
    for row, values in parts.items():
        try:
            population[row] = fsum(values)
        except OverflowError:
            # Counts are nonnegative. Preserve the existing infinite row
            # total when finite individual flanks exceed float64 together.
            population[row] = np.inf
    return population


def _limit_exchange_weights(counts, totals, rows, weights, masses, edge_group):
    """Protect small endpoints and trace mass while limiting moment growth."""
    tiny = np.finfo(float).tiny
    with np.errstate(under="ignore"):
        small = (counts > 0) & (counts < tiny * weights[rows, None])
    edges, ends = np.nonzero(small)
    # Keep the largest feasible scale to limit the cached diameter moment.
    # The smallest endpoint can require going below the binary neighbor.
    upper = weights.copy()
    np.minimum.at(weights, rows[edges], counts[edges, ends] / tiny)
    with np.errstate(under="ignore", over="ignore"):
        relative = counts / weights[rows, None]
    trace, limit, _, _ = _lost_trace(
        masses, counts, relative, weights[rows], rows, edge_group
    )
    np.minimum.at(weights, rows[trace], limit)
    if not edges.size and not trace.size:
        return
    # An unchanged trace proposal still needs a trial with all its flanks.
    constrained = weights != upper
    constrained[rows[trace]] = True
    constrained = constrained[rows]
    shared = rows[constrained]
    physical = counts[constrained]
    expected = totals[constrained]
    # Match _get_shape_packet and get_row_population. Flanks are local
    # first, but the packet sums each subgroup before visiting the groups
    # in (row, origin) order. Keep that order when selecting active rows.
    _, first, group = np.unique(
        edge_group[constrained], return_index=True, return_inverse=True
    )
    group_rows = shared[first]
    # Target the represented totals rounded once. Only the trial values
    # follow packet reduction order. Subgroup counts also carry charge.
    population = _physical_count_sums(shared, expected, weights.size)
    subgroup = _physical_count_sums(group, expected, first.size)
    # Check the starting weight and every refinement, including the last.
    for remaining in range(np.finfo(float).nmant + 1, -1, -1):
        trial = weights[shared]
        with np.errstate(over="ignore", under="ignore"):
            relative = physical / trial[:, None]
            failed = (relative * trial[:, None] != physical).any(axis=1)
            flanks = relative.sum(1)
            failed |= flanks * trial != expected
            group_count = np.bincount(group, weights=flanks)
            failed |= group_count[group] * trial != subgroup[group]
            row_count = np.bincount(group_rows, weights=group_count)
            failed |= row_count[shared] * trial != population[shared]
        trace, limit, fallback, _ = _lost_trace(
            masses[constrained], physical, relative, trial, shared, group
        )
        lower = np.ldexp(1.0, np.frexp(trial)[1] - 1)
        failed &= trial > lower
        if not failed.any() and not trace.size:
            break
        if remaining == 0:
            # Only unresolved rows need physical units. The caller checks
            # their traces and closes any split against its source total.
            failed[trace] = True
            weights[shared[failed]] = 1.0
            break
        step = np.ldexp(lower[failed], 1 - remaining)
        candidate = (np.ceil(trial[failed] / step) - 1) * step
        # Below unit weight, rounding to a binary grid can repeat the same
        # count error throughout a valid trace interval. Keep the offset
        # from the trace boundary while doubling the stride.
        weights[shared[failed]] = np.where(
            trial[failed] < 1.0,
            np.maximum(lower[failed], trial[failed] - step),
            candidate,
        )
        # A single trace can stall while another material or the count
        # still offers a smaller weight. Try that weight before falling back.
        affected = shared[trace]
        np.minimum.at(weights, affected, limit)
        stalled = weights[affected] >= trial[trace]
        np.minimum.at(weights, affected[stalled], fallback[stalled])


def _stored_trace_sums(amount, index, edge, edge_group):
    """Add the selected endpoint masses in the inventory readers' order."""
    sums = np.bincount(index, weights=amount)
    # Below twice the normal threshold the spacing is still one minimum
    # mass unit. Above it, even a sum of subnormals can depend on order.
    if not (sums >= 2 * np.finfo(float).tiny).any():
        return sums
    flanks, inverse = np.unique(
        np.column_stack((index, edge)), axis=0, return_inverse=True
    )
    by_flank = np.bincount(inverse, weights=amount)
    groups, inverse = np.unique(
        np.column_stack((flanks[:, 0], edge_group[flanks[:, 1]])),
        axis=0,
        return_inverse=True,
    )
    by_group = np.bincount(inverse, weights=by_flank)
    return np.bincount(groups[:, 0], weights=by_group)


def _lost_trace(masses, counts, relative, scale, rows, edge_group):
    """Return lost flanks, limits, alternatives and rows with wide sums."""
    with np.errstate(under="ignore", over="ignore"):
        # An overflowing trial already fails the count check. Do not
        # multiply an absent material by its infinite trial count.
        stored = np.multiply(
            masses,
            relative[:, :, None],
            out=np.zeros_like(masses),
            where=masses > 0,
        )
        edge, end, material = np.nonzero(
            (stored < np.finfo(float).tiny)
            & (masses > 0)
            & (counts[:, :, None] > 0)
        )
        mass = masses[edge, end, material]
        count = counts[edge, end]
        physical = mass * count
        if (physical == 0).any():
            raise ValueError("unrepresentable statistical exchange inventory")
        individual = stored[edge, end, material]
        amount = individual
        wide = edge[:0]
        # Both inventory readers sum each material on the row before
        # applying its weight. Rounding the weighted sum need not match
        # the sum of the individually recovered contributions.
        if edge.size > 1:
            _, first, index, size = np.unique(
                rows[edge] * masses.shape[2] + material,
                return_index=True,
                return_inverse=True,
                return_counts=True,
            )
            shared = size > 1
            # Each physical product can round before the sum (e.g. two
            # 1.5-unit contributions). Sum the exact binary inputs for
            # shared traces only, then round the row mass once.
            totals = [Fraction() for _ in first]
            for group, m, n in zip(index, mass, count, strict=True):
                if shared[group]:
                    totals[group] += Fraction(m) * Fraction(n)
            sums = _stored_trace_sums(amount, index, edge, edge_group)
            wide = rows[edge[first[sums >= 2 * np.finfo(float).tiny]]]
            edge = np.concatenate((edge, edge[first[shared]]))
            amount = np.concatenate((amount, sums[shared]))
            physical = np.concatenate(
                (physical, np.asarray(totals, dtype=float)[shared])
            )
        recovered = amount * scale[edge]
        lost = recovered != physical
        # Stored subnormal masses are whole multiples of the smallest kg
        # unit. If the product fell short, try one more unit. Otherwise
        # reduce the scale to recover the physical mass at this amount.
        short = recovered < physical
        amount = np.where(short, np.nextafter(amount, np.inf), amount)
        limit = physical[lost] / amount[lost]
        if edge.size > 1:
            # Two materials can share a rounding interval without either
            # center falling inside the other. Try just below its upper
            # boundary, then verify the actual products on the next trial.
            multiple = np.bincount(rows[edge])[rows[edge[lost]]] > 1
            radius = 0.5 * (
                np.finfo(float).smallest_subnormal / amount[lost][multiple]
            )
            limit[multiple] = np.nextafter(limit[multiple] + radius, 0.0)
        affected = edge[lost]
        fallback = limit
        if (limit >= scale[affected]).any():
            # A short contribution needs another stored unit. Step just
            # below the weight where its unrounded mass crosses the next
            # half unit. For a sum, try the first constituent to change.
            # Neither half a unit nor the exact product need fit a float.
            half = Fraction(np.finfo(float).smallest_subnormal) / 2
            # A stored zero can put the transition above float64 range.
            # Bound each constituent before conversion and row reduction.
            bounds = scale[edge[: individual.size]]
            transition = np.asarray(
                [
                    min(
                        Fraction(bound),
                        Fraction(m) * Fraction(n) / (Fraction(value) + half),
                    )
                    for m, n, value, bound in zip(
                        mass, count, individual, bounds, strict=True
                    )
                ],
                dtype=float,
            )
            if edge.size > 1:
                first_change = np.zeros(size.size)
                np.maximum.at(first_change, index, transition)
                transition = np.concatenate((transition, first_change[shared]))
            fallback = np.nextafter(transition[lost], 0.0)
            # No count adjustment can recover a positive mass while its
            # stored value is zero. Cap the trial at that first change.
            missing = recovered[lost] == 0
            limit[missing] = np.minimum(limit[missing], fallback[missing])
        return affected, limit, fallback, wide


def _close_exchange_counts(relative, totals, scale):
    """Close each split in place and reject nonfinite stored counts."""
    # Close the split as in coagulation. Subtract the larger endpoint
    # back to preserve the exact total even for asymmetric flanks.
    with np.errstate(over="ignore"):
        flanks = relative.sum(1)
        if not np.isfinite(flanks).all():
            raise ValueError("unrepresentable statistical exchange count")
        repair = np.flatnonzero(flanks * scale != totals)
    if repair.size:
        with np.errstate(over="ignore"):
            target = totals[repair] / scale[repair]
        if not np.isfinite(target).all():
            raise ValueError("unrepresentable statistical exchange count")
        small = relative[repair].argmin(axis=1)
        large = target - relative[repair, small]
        relative[repair, 1 - small] = large
        relative[repair, small] = target - large
        with np.errstate(over="ignore"):
            recovered = relative.sum(1) * scale
        if not np.array_equal(recovered, totals):
            raise ValueError("unrepresentable statistical exchange count")
    return bool(repair.size)


def _pack_exchange_counts(
    counts,
    totals,
    rows,
    weights,
    masses,
    originals=(),
    *,
    edge_group=None,
    repack_rows=None,
):
    """Pack physical flanks at their source totals, adjusting weights in place.

    Each total comes from summing the source endpoints *before* scaling.
    Independently scaled endpoints need not add back to that same value.
    """
    if edge_group is None:
        edge_group = np.arange(rows.size)
    scale = weights[rows]
    with np.errstate(over="ignore", under="ignore"):
        relative = counts / scale[:, None]
        for edge, original in enumerate(originals):
            if original is not None:
                relative[edge] = original
        changed = (relative * scale[:, None] != counts).any(axis=1)
        changed |= relative.sum(1) * scale != totals
        changed |= ((counts > 0) & (relative < np.finfo(float).tiny)).any(
            axis=1
        )
    if repack_rows is not None:
        changed |= repack_rows[rows]
    trace, _, _, wide = _lost_trace(
        masses, counts, relative, scale, rows, edge_group
    )
    changed[trace] = True
    if not changed.any():
        return relative
    # Prefer the upper adjacent power of two so cached mass and diameter
    # moments do not grow. Use the lower neighbor at the exponent limit.
    mantissa, exponent = np.frexp(scale[changed])
    exponent -= (mantissa == 0.5) | (exponent == np.finfo(float).maxexp)
    weights[rows[changed]] = np.ldexp(1.0, exponent)
    # Allow a full interval above the binary neighbor for traces.
    # One stored unit at weight 65 can keep the moment finite where
    # two units at 32.5 cannot. When the shared sum already spans
    # multiple float spacings, start at the adjacent binary scale to
    # retain the low bits needed for the published inventory.
    if wide.size:
        trace = trace[~np.isin(rows[trace], wide)]
    above = np.frexp(weights[rows[trace]])[1]
    weights[rows[trace]] = np.ldexp(
        1.0, np.minimum(above, np.finfo(float).maxexp - 1)
    )
    _limit_exchange_weights(counts, totals, rows, weights, masses, edge_group)
    repack = scale != weights[rows]
    with np.errstate(over="ignore"):
        relative[repack] = counts[repack] / weights[rows[repack], None]
    # A binary scale can still round away a trace species or water in the
    # per-weight inventory. If physical units already failed, a half-unit
    # scale can retain half-integer contributions until the row is summed.
    trace, _, _, _ = _lost_trace(
        masses, counts, relative, weights[rows], rows, edge_group
    )
    if trace.size:
        affected = rows[trace]
        weights[affected] = np.where(weights[affected] == 1.0, 0.5, 1.0)
        direct = np.isin(rows, affected)
        with np.errstate(over="ignore"):
            relative[direct] = counts[direct] / weights[rows[direct], None]
    repaired = _close_exchange_counts(relative, totals, weights[rows])
    if (repaired or trace.size) and _lost_trace(
        masses, counts, relative, weights[rows], rows, edge_group
    )[0].size:
        raise ValueError("unrepresentable statistical exchange inventory")
    return relative


def _retained_count_drift(relative, before, after, fraction, expected):
    """Detect lost integers and exactly representable shares of a count."""
    with np.errstate(over="ignore"):
        changed = relative * after != expected
        original = relative * before
    # A fractional sum of scaled flanks may differ from scaling their
    # sum. Repack only if the latter product equals the target exactly.
    for i in np.flatnonzero(changed & (expected != np.floor(expected))):
        changed[i] = (
            np.isfinite(original[i])
            and Fraction(original[i]) * Fraction(fraction) == expected[i]
        )
    return changed


def _retain_donor(box, packet, fraction):
    """Reuse the donor's geometry if scaling preserves counts and traces."""
    if fraction == 1:
        return box
    packet = deepcopy(packet)
    rows = packet["row"][packet["edge_group"]]
    nodes = packet["node_count"]
    before = box.weight
    source = before[rows]
    totals = nodes.sum(1) * source * fraction
    box.weight = before * fraction
    counts = nodes * source[:, None] * fraction
    trace, _, _, _ = _lost_trace(
        packet["node_mass"],
        counts,
        nodes,
        box.weight[rows],
        rows,
        packet["edge_group"],
    )
    # Scaling can preserve each flank yet change a row or subgroup
    # count. Charge is applied to each subgroup separately.
    repack_rows = np.zeros(box.weight.size, dtype=bool)
    if rows.size > box.weight.size:
        published = np.bincount(
            packet["row"], weights=packet["count"], minlength=box.weight.size
        )
        expected = _physical_count_sums(rows, totals, box.weight.size)
        repack_rows = _retained_count_drift(
            published, before, box.weight, fraction, expected
        )
    if rows.size > packet["count"].size:
        subgroup = _physical_count_sums(
            packet["edge_group"], totals, packet["count"].size
        )
        group_rows = packet["row"]
        changed = _retained_count_drift(
            packet["count"],
            before[group_rows],
            box.weight[group_rows],
            fraction,
            subgroup,
        )
        repack_rows[group_rows[changed]] = True
    if (
        not repack_rows.any()
        and not trace.size
        and np.array_equal(nodes.sum(1) * box.weight[rows], totals)
    ):
        box.packet = packet
        return box
    box.packet = _get_shape_packet(
        packet["registry"],
        packet["rho"],
        packet["row"],
        packet["charge"],
        packet["edge_group"],
        packet["node_mass"],
        _pack_exchange_counts(
            counts,
            totals,
            rows,
            box.weight,
            packet["node_mass"],
            nodes,
            edge_group=packet["edge_group"],
            repack_rows=repack_rows,
        ),
        packet["draws"],
        resolution=packet["resolution"],
        controller=bool(packet["controller"]),
        exchange_origin=packet["exchange_origin"],
    )
    return box


def _combine_flank(mass, parts, draws, original):
    """Sum compatible fragments once, retaining the first diagnostic budget."""
    if len(parts) == 1:
        counts, total = parts[0]
        return mass, counts, total, draws, original
    # A running sum can move a reunited count across the binomial gate.
    # Sum the physical totals independently of the two shape endpoints.
    counts, totals = zip(*parts, strict=True)
    left, right = zip(*counts, strict=True)
    return mass, np.array([fsum(left), fsum(right)]), fsum(totals), draws, None


def _receiver(particles, packets, index, weights):
    """Keep local rows and map incoming shapes by wet mass, without redraws.

    Identical flanks within an incoming subgroup add their endpoint counts.
    Separate donor subgroups keep their distinct-member corrections even
    when the row budget places them together.
    """
    from particula.dynamics.coagulation.statistical_coagulation import (
        _daughter_rows,
    )

    box = deepcopy(particles.boxes[index])
    sources = sorted(
        np.flatnonzero(weights), key=lambda i: particles.box_ids[i]
    )
    if sources == [index]:
        return _retain_donor(box, packets[index], weights[index])
    # Merge only identical affine flanks. Summing their linear number
    # densities preserves the entire distribution, including point masses.
    edges: dict[
        tuple[int, bytes, int, int],
        tuple[
            np.ndarray, list[tuple[np.ndarray, float]], int, np.ndarray | None
        ],
    ] = {}
    local = {}
    if weights[index]:
        sources.remove(index)
        sources.insert(0, index)
        packet = packets[index]
        local = dict(zip(packet["exchange_origin"], packet["row"], strict=True))
    for source in sources:
        packet = packets[source]
        for edge, group in enumerate(packet["edge_group"]):
            row = packet["row"][group]
            mass = packet["node_mass"][edge]
            charge = int(packet["charge"][group])
            # Equal flank shapes from different finite populations must
            # retain separate self-collision corrections.
            key = (
                charge,
                mass.tobytes(),
                int(packet["resolution"][edge]),
                packet["exchange_origin"][group],
            )
            nodes = packet["node_count"][edge]
            scale = particles.boxes[source].weight[row]
            count = nodes * scale * weights[source]
            total = nodes.sum() * scale * weights[source]
            if key in edges:
                edges[key][1].append((count, total))
            else:
                original = (
                    nodes if source == index and weights[source] == 1 else None
                )
                edges[key] = (
                    mass,
                    [(count, total)],
                    packet["draws"][edge],
                    original,
                )
    if not edges:
        box.weight = box.weight[:0]
        box.role = box.role[:0]
        box.row_ids = box.row_ids[:0]
        empty_mass = np.empty((0, 2, particles.n_species + 1))
        empty = np.empty(0, dtype=int)
        box.packet = _get_shape_packet(
            box.packet["registry"],
            box.packet["rho"],
            empty,
            empty,
            empty,
            empty_mass,
            np.empty((0, 2)),
            empty,
        )
        return box
    edge_masses, edge_counts, edge_totals, edge_draws, originals = zip(
        *(_combine_flank(*edge) for edge in edges.values()), strict=True
    )
    masses, counts = np.array(edge_masses), np.array(edge_counts)
    totals = np.array(edge_totals)
    draws = _pack_draw_budgets(list(map(int, edge_draws)))
    charges = np.array([key[0] for key in edges])
    resolution = np.array([key[2] for key in edges])
    wet_mass = (masses.sum(2) * counts).sum(1)
    origins = np.array([key[3] for key in edges], dtype=np.int64)
    rows = np.array([local.get(origin, -1) for origin in origins], dtype=int)
    new = rows < 0
    old_rows = np.arange(len(box.weight) if local else 0)
    local_rows = rows[~new]
    local_count = totals[~new]
    wet_mean = np.bincount(local_rows, weights=wet_mass[~new]) / np.bincount(
        local_rows, weights=local_count
    )
    _, product, centers = _group_products(
        origins[new], wet_mass[new], totals[new]
    )
    incoming, box.row_ids, box.role, box.weight = _daughter_rows(
        box,
        old_rows,
        centers,
        particles.capacity,
        particles.buffer_capacity,
        wet_mean,
    )
    box.role[len(old_rows) :] *= 3
    rows[new] = incoming[product]
    labels, first, edge_group = np.unique(
        np.column_stack((rows, origins)),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    if not np.array_equal(charges, charges[first][edge_group]):
        raise ValueError(
            "inconsistent charges for a statistical exchange subgroup"
        )
    box.packet = _get_shape_packet(
        box.packet["registry"],
        box.packet["rho"],
        labels[:, 0],
        charges[first],
        edge_group,
        masses,
        _pack_exchange_counts(
            counts,
            totals,
            rows,
            box.weight,
            masses,
            originals,
            edge_group=edge_group,
        ),
        draws,
        resolution=resolution,
        controller=bool(packets[index]["controller"]),
        exchange_origin=origins[first],
    )
    return box
