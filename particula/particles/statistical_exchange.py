"""Conservative exchange of fitted statistical shapes between fixed boxes."""

from copy import deepcopy
from dataclasses import dataclass, replace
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


def _pack_exchange_counts(counts, rows, weights):
    """Store physical endpoint counts, adjusting lossy row weights in place."""
    # Loss sums the relative endpoints before applying the row weight.
    # Check that order too, even when both endpoints round-trip separately.
    scale = weights[rows]
    with np.errstate(over="ignore", under="ignore"):
        relative = counts / scale[:, None]
        changed = (relative * scale[:, None] != counts).any(axis=1)
        changed |= relative.sum(1) * scale != counts.sum(1)
    if changed.any():
        # As in coagulation, move toward unity to the adjacent power of
        # two. Repack the entire row, including its retained local flanks.
        old = scale[changed]
        weights[rows[changed]] = np.ldexp(1.0, np.frexp(old)[1] - (old >= 1))
        relative = counts / weights[rows, None]
    return relative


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
        box.weight *= weights[index]
        if weights[index] != 1:
            # A partial donor must remember the same keys as its receivers.
            box.packet = deepcopy(packets[index])
        return box
    # Merge only identical affine flanks. Summing their linear number
    # densities preserves the entire distribution, including point masses.
    edges = {}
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
            count = (
                packet["node_count"][edge]
                * particles.boxes[source].weight[row]
                * weights[source]
            )
            if key in edges:
                edges[key][1][:] += count
            else:
                edges[key] = (mass, count, packet["draws"][edge])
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
    edge_masses, edge_counts, edge_draws = zip(*edges.values(), strict=True)
    masses, counts = np.array(edge_masses), np.array(edge_counts)
    draws = _pack_draw_budgets(list(map(int, edge_draws)))
    charges = np.array([key[0] for key in edges])
    resolution = np.array([key[2] for key in edges])
    wet_mass = (masses.sum(2) * counts).sum(1)
    origins = np.array([key[3] for key in edges], dtype=np.int64)
    rows = np.array([local.get(origin, -1) for origin in origins], dtype=int)
    new = rows < 0
    old_rows = np.arange(len(box.weight) if local else 0)
    local_rows = rows[~new]
    local_count = counts[~new].sum(1)
    wet_mean = np.bincount(local_rows, weights=wet_mass[~new]) / np.bincount(
        local_rows, weights=local_count
    )
    _, product, centers = _group_products(
        origins[new], wet_mass[new], counts[new].sum(1)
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
        _pack_exchange_counts(counts, rows, box.weight),
        draws,
        resolution=resolution,
        controller=bool(packets[index]["controller"]),
        exchange_origin=origins[first],
    )
    return box
