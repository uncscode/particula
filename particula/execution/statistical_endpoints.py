"""Host boundaries of the fixed-capacity statistical endpoint carrier."""

from dataclasses import dataclass, replace
from numbers import Integral
from typing import Any

import numpy as np

from particula.aerosol import Aerosol
from particula.dynamics.coagulation.statistical_coagulation import (
    _daughter_rows,
    validate_statistical_cohorts,
)
from particula.dynamics.condensation.statistical_condensation import (
    _validate_node_aerosol,
)
from particula.execution._statistical_session import _stream_words
from particula.execution.statistical_coupling import StatisticalCoupling
from particula.particles import ParticleData
from particula.particles._statistical.condensation_shape import (
    _get_condensation_shape,
    _get_initial_cloud_allocation,
    _get_shape_packet,
    _refine_flanks,
)
from particula.particles._statistical.packet_ops import MIN_POSITIVE_COUNT
from particula.particles.statistical_exchange import _get_exchange_packets


def _get_endpoint_intervals(state, growth, collision):
    """Validate the shared water lane and select the finer solver resolution."""
    particles = state.particles
    particles.validate_representation()
    if growth is not None:
        water_index = _validate_node_aerosol(growth, state)
        if (
            isinstance(water_index, bool)
            or not isinstance(water_index, Integral)
            or water_index != particles.n_species
        ):
            raise ValueError("coupled statistical processes require water last")
    intervals = 1
    for process in (growth, collision):
        if process is not None:
            requested = process.statistical_flank_intervals
            if (
                isinstance(requested, bool)
                or not isinstance(requested, Integral)
                or requested < 1
            ):
                raise ValueError("flank intervals must be a positive integer")
            intervals = max(intervals, int(requested))
    return intervals


def _get_endpoint_packets(particles, intervals, collision, capacity):
    """Bound the full-rank workspace before subdividing any packet."""
    limit = np.iinfo(np.int32).max // 2
    if capacity is None:
        limit -= particles.capacity + particles.buffer_capacity
    elif (
        isinstance(capacity, bool)
        or not isinstance(capacity, Integral)
        or not 1 <= capacity <= limit
    ):
        raise ValueError(
            "statistical_capacity must accommodate all fitted flanks"
        )
    else:
        limit = int(capacity)
    # Check all boxes at the stricter solver resolution before allocating
    # any subdivisions. Rank compression would underestimate the pair count.
    shapes = _get_exchange_packets(particles)
    for shape_packet in shapes:
        if collision is not None:
            try:
                validate_statistical_cohorts(
                    shape_packet,
                    intervals,
                    collision.statistical_max_pair_evaluations,
                )
            except OverflowError as error:
                raise ValueError(
                    "initial statistical pair budget exceeded"
                ) from error
        try:
            validate_statistical_cohorts(
                shape_packet, intervals, 0, max_cohorts=limit
            )
        except OverflowError as error:
            raise ValueError(
                "statistical_capacity must accommodate all fitted flanks"
            ) from error
    packets = tuple(
        _refine_flanks(packet, intervals, row_weights=box.weight)
        for packet, box in zip(shapes, particles.boxes, strict=True)
    )
    if capacity is None:
        capacity = (
            max(len(packet["edge_group"]) for packet in packets)
            + particles.capacity
            + particles.buffer_capacity
        )
    return packets, capacity


def _validate_endpoint_counts(counts, occupied, origins):
    """Require normal endpoints and finite flank and subgroup totals."""
    if np.any(occupied & (counts < MIN_POSITIVE_COUNT)):
        raise ValueError("statistical endpoint count below MIN_POSITIVE_COUNT")
    with np.errstate(over="ignore"):
        totals = counts.sum(axis=1)
        if not np.isfinite(totals).all():
            raise ValueError("nonfinite statistical flank total")
        # Snapshot rejoins flanks by origin even after different growth.
        live = occupied.any(axis=1)
        groups = np.unique(origins[live], return_inverse=True)[1]
        if not np.isfinite(np.bincount(groups, weights=totals[live])).all():
            raise ValueError("nonfinite statistical subgroup total")


def build_endpoints(state, growth, collision, capacity):
    """Allocate two physical endpoints per flank with a fixed vacant reserve.

    Args:
        state: Detached statistical aerosol.
        growth: Optional fixed-step solver. Liquid water must be last.
        collision: Optional full-pair process with its own minimum resolution.
        capacity: Total flank slots per box, including initially idle slots.

    Returns:
        Native solver workspace and integer metadata for the fitted flanks.
    """
    particles = state.particles
    intervals = _get_endpoint_intervals(state, growth, collision)
    packets, capacity = _get_endpoint_packets(
        particles, intervals, collision, capacity
    )
    shape = (particles.n_boxes, 2 * int(capacity))
    masses = np.zeros((*shape, particles.n_species + 1))
    counts = np.zeros(shape)
    charge = np.zeros(shape)
    labels = np.zeros((particles.n_boxes, int(capacity), 5), dtype=np.int64)
    for index, packet in enumerate(packets):
        groups = packet["edge_group"]
        rows = packet["row"][groups]
        size = len(groups)
        if np.any((packet["charge"] > 2**53) | (packet["charge"] < -(2**53))):
            raise ValueError("endpoint charge exceeds exact float64 range")
        if int(packet["draws"].max(initial=0)) > np.iinfo(np.int64).max:
            raise OverflowError(
                "diagnostic draws exceed signed endpoint labels"
            )
        # Stacking unsigned budgets with signed metadata can promote to float.
        live = labels[index, :size]
        live[:, 0] = rows
        live[:, 1] = groups
        live[:, 2] = packet["draws"]
        live[:, 3] = packet["resolution"]
        live[:, 4] = packet["exchange_origin"][groups]
        weights = particles.boxes[index].weight[rows]
        # Refinement can split a valid flank below the physical count floor.
        # Use the unscaled mask so underflow to zero cannot retire a live node.
        relative = packet["node_count"]
        with np.errstate(under="ignore", over="ignore"):
            physical = relative * weights[:, None]
        _validate_endpoint_counts(physical, relative > 0, live[:, 4])
        counts[index, : 2 * size] = physical.ravel()
        charge[index, : 2 * size] = np.repeat(packet["charge"][groups], 2)
        masses[index, : 2 * size] = packet["node_mass"].reshape(
            2 * size, particles.n_species + 1
        )
    charge[counts == 0] = 0
    nodes = ParticleData(
        masses=masses,
        population=counts,
        charge=charge,
        density=np.r_[particles.density, 1000.0],
        volume=particles.volume.copy(),
        distribution_type="particle_resolved",
    )
    return Aerosol(
        particles=nodes,
        gas=state.gas.copy(),
        environment=state.environment.copy(),
    ), labels


def _mean_wet_mass(groups, mass, counts):
    """Return count-weighted kg per member for each row or incoming origin.

    Each flank has two endpoints. Scale the positive terms of each sum
    by a common power of two before reducing, so neither the extensive
    wet mass nor the row count has to fit in float64.
    """
    flank, end = np.nonzero(counts)
    group = groups[flank]
    number, count_exp = np.frexp(counts[flank, end])
    wet, mass_exp = np.frexp(mass.sum(axis=2)[flank, end])
    size = group.max(initial=-1) + 1

    def scaled_sum(fraction, exponent):
        shift = np.full(size, exponent.min(initial=0))
        np.maximum.at(shift, group, exponent)
        # Preserve the original endpoint, then flank, addition order.
        terms = np.zeros_like(counts)
        with np.errstate(under="ignore"):
            terms[flank, end] = np.ldexp(fraction, exponent - shift[group])
        return np.bincount(groups, weights=terms.sum(axis=1)), shift

    total, count_shift = scaled_sum(number, count_exp)
    inventory, mass_shift = scaled_sum(wet * number, mass_exp + count_exp)
    return np.ldexp(inventory / total, mass_shift - count_shift)


def _restore_box(particles, index, nodes, labels):
    """Rebuild native rows from live flanks, retaining each product's role."""
    box = particles.boxes[index]
    counts = nodes.population[index].reshape(-1, 2)
    live = counts.sum(1) > 0
    counts = counts[live]
    mass = nodes.masses[index].reshape(-1, 2, particles.n_species + 1)[live]
    charge = nodes.charge[index].reshape(-1, 2)[live]
    charge = charge[
        np.arange(len(counts)), (counts[:, 0] == 0).astype(int)
    ].astype(np.int64)
    row, group, draws, resolution, origins = labels[live].T.copy()
    # Fractions that grew differently can rejoin as distinct flanks of
    # the same local subgroup. Keep the original row for all such flanks.
    local_groups = {
        origin: (home, subgroup)
        for origin, home, subgroup in zip(origins, row, group, strict=True)
        if home >= 0
    }
    for slot in np.flatnonzero(row < 0):
        if origins[slot] in local_groups:
            row[slot], group[slot] = local_groups[origins[slot]]
    original = row >= 0
    retained, local = np.unique(row[original], return_inverse=True)
    total = counts.sum(1)
    # Allocate new rows in first-encounter order, even for nonmonotone IDs.
    _, first, inverse = np.unique(
        origins[~original], return_index=True, return_inverse=True
    )
    order = np.argsort(first)
    first_product = first[order]
    product = np.argsort(order)[inverse]
    groups = np.empty_like(row)
    groups[original] = local
    groups[~original] = len(retained) + product
    means = _mean_wet_mass(groups, mass, counts)
    destinations, ids, roles, weights = _daughter_rows(
        box,
        retained,
        means[len(retained) :],
        particles.capacity,
        particles.buffer_capacity,
        means[: len(retained)],
    )
    new = len(ids) - len(retained)
    roles[len(retained) :] *= (-row[~original][first_product[:new]]).astype(
        np.uint8
    )
    row[original] = local
    row[~original] = destinations[product]
    # A binary scale preserves integer counts for the next binomial draw.
    largest = np.zeros_like(weights)
    np.maximum.at(largest, row, total)
    exponent = np.frexp(largest)[1] - 1
    # A shared row must also keep its smallest active endpoint normal
    # after division. Bound the scale in exponents to avoid overflow.
    smallest = np.min(counts, axis=1, where=counts > 0, initial=np.inf)
    limit = np.frexp(smallest)[1] - np.frexp(MIN_POSITIVE_COUNT)[1]
    np.minimum.at(exponent, row, limit)
    weights = np.ldexp(1.0, exponent)
    group[~original] = len(labels) + product
    pairs, first, edges = np.unique(
        np.column_stack((row, group)),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    packet = box.packet
    if not packet.get("controller", False):
        box.allocation[0] = _get_initial_cloud_allocation(
            _get_condensation_shape(packet, max_ranks=None), box.weight
        )
    box.packet = _get_shape_packet(
        packet["registry"],
        packet["rho"],
        pairs[:, 0],
        charge[first],
        edges,
        mass,
        counts / weights[row, None],
        draws,
        resolution=resolution,
        controller=True,
        exchange_origin=origins[first],
    )
    box.row_ids, box.role, box.weight = ids, roles, weights


def _has_completed_cycle(progress, time_step):
    """Only defer checks after real progress with active device operations."""
    return (
        progress.completed_steps > 0
        and progress.simulated_time > 0
        and time_step > 0
    )


@dataclass
class StatisticalPipeline:
    """Binding metadata and device continuation arrays.

    Attributes:
        state: Detached initial fitted template with clock origins.
        coupling: Frozen map, ion species and kinetic settings.
        signature: Data-only identity of the ordered process configuration.
        side: Labels, current pools, RNG keys and counters in box order,
            followed by the next unused network-wide product origin.
        source: Detached birth process for forcing-domain validation.
        precursor_writer: Whether an earlier stage can change the source gas.
    """

    state: Any
    coupling: StatisticalCoupling
    signature: tuple
    side: tuple
    source: Any
    precursor_writer: bool

    def restore(self, nodes, elapsed):
        """Download only at observation and advance the physical clocks once."""
        labels, _, keys, counters, _ = self.side
        particles = self.state.particles.copy()
        if not elapsed:
            # No endpoint transport yet. Preserve the original packet
            # version, row scales, draw metadata and controller state.
            return particles
        for index, (box, metadata, key, counter) in enumerate(
            zip(
                particles.boxes,
                labels.numpy(),
                keys.numpy(),
                counters.numpy(),
                strict=True,
            )
        ):
            _restore_box(particles, index, nodes, metadata)
            box.clock += elapsed
            box.rng[:] = key, counter
        particles.validate_representation()
        return particles

    def inventory(self):
        """Return a detached snapshot of the statistical ion inventory.

        Returns:
            A StatisticalIonInventory or None if no inventory is bound.
            Its counts array has shape (n_boxes, 3) with physical counts
            of positive ions, negative ions and neutral products, in that
            order, independent of the dry species order.
        """
        ions = self.coupling.ions
        return (
            None
            if ions is None
            else replace(ions, counts=self.side[1].numpy().copy())
        )

    def checkpoint(self, inner):
        """Pair canonical native bytes with the fixed statistical topology."""
        from particula.execution.prepared_types import (
            StatisticalPipelineCheckpoint,
        )

        return StatisticalPipelineCheckpoint(
            inner,
            self.signature,
            self.coupling.identity(self.state.particles),
            self.coupling.pack(self.state),
            tuple(array.numpy().copy() for array in self.side),
        )

    def validate_forcing(self, owner, updates, concentration=None):
        """Check changes against current gas and temperature at a barrier.

        A birth law can depend on the preceding gas depletion or heating.
        Only read the small forcing arrays, never particle state, and only
        when validating an explicit host update to a source simulation.
        """
        if self.coupling.kinetics is not None and (
            np.any(updates.get("temperature", 298.15) != 298.15)
            or np.any(updates.get("pressure", 101325.0) != 101325.0)
        ):
            raise ValueError("LF2013 requires 298.15 K and 101325 Pa")
        if self.source is None:
            return
        from particula.dynamics.nucleation.statistical_source import (
            validate_statistical_source,
        )
        from particula.gpu.conversion import (
            from_warp_environment_data,
            from_warp_gas_data,
        )

        owner.synchronize()
        with owner._scope():
            gas = from_warp_gas_data(
                owner._session.gas, name=list(self.state.gas.name), sync=False
            ).copy()
            environment = from_warp_environment_data(
                owner._session.environment, sync=False
            ).copy()
        for name, values in updates.items():
            getattr(environment, name)[:] = values
        if concentration is not None:
            gas.concentration[:] = concentration
        validate_statistical_source(
            self.source,
            self.state.particles,
            gas,
            environment,
            domain_only=True,
            defer_saturation=owner._refresh is not None,
            defer_precursor=(
                concentration is None
                and self.precursor_writer
                and _has_completed_cycle(owner, owner.time_step)
            ),
        )


def initial_side(labels, particles, coupling, seed, logical_ids):
    """Initialize continuation state using stable box identities."""
    keys = _stream_words(particles, seed, logical_ids, "coagulation")
    pools = (
        np.zeros((particles.n_boxes, 3))
        if coupling.ions is None
        else coupling.ions.counts
    )
    highest = int(labels[:, :, 4].max())
    if highest >= np.iinfo(np.int64).max:
        raise OverflowError("statistical exchange subgroup IDs exhausted")
    next_origin = np.array([highest + 1], dtype=np.int64)
    return labels, pools, keys, np.zeros_like(keys), next_origin
