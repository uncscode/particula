"""Propose warm water exchange on transported statistical particles.

The native statistical layout owns quadrature and restoration. The NumPy
host interval owns the κ-Köhler growth law, integration and air feedback.
"""

from dataclasses import dataclass
from math import fsum

import numpy as np
from numpy.typing import NDArray

from particula.aerosol import Aerosol
from particula.dynamics.condensation.statistical_condensation import (
    StatisticalCondensationLayout,
)
from particula.dynamics.forced_parcel import (
    HostIntervalTrial,
    IntervalControls,
    IntervalForcing,
    ParcelBatch,
    WaterParcel,
    advance_host_interval,
)
from particula.particles import ParticleData, StatisticalParticleData
from particula.particles._statistical import packet_ops

__all__ = ["StatisticalHostIntervalTrial", "advance_statistical_host_interval"]


@dataclass(frozen=True)
class StatisticalHostIntervalTrial:
    """Detached proposal in physical box order, without activation history.

    Attributes:
        start_s: Opening host time in seconds.
        end_s: Proposed host time in seconds.
        cell_id: Physical box IDs in forcing order.
        particles: Native statistical population at the proposed endpoint.
        vapor_kg: Whole-interval vapor added to each cell (kg).
        heat_net_J: Whole-interval latent heat added to each cell (J).
    """

    start_s: float
    end_s: float
    cell_id: NDArray[np.int64]
    particles: StatisticalParticleData
    vapor_kg: NDArray[np.float64]
    heat_net_J: NDArray[np.float64]  # noqa: N815


def _check_opening(state: Aerosol[StatisticalParticleData]) -> None:
    """Reject unsupported inputs before decoding into float64 nodes."""
    if not isinstance(state, Aerosol) or not isinstance(
        state.particles, StatisticalParticleData
    ):
        raise ValueError("expected an Aerosol with StatisticalParticleData")
    if state.fields.specs:
        raise ValueError("statistical growth cannot advance extension fields")
    particles = state.particles
    if (
        particles.n_species != 1
        or not isinstance(particles.species[0], str)
        or particles.species[0].strip().lower() in ("water", "h2o")
    ):
        raise ValueError("expected one dry species with separate liquid water")
    for box in particles.boxes:
        if any(
            np.ma.isMaskedArray(value)
            for value in (
                particles.volume,
                box.weight,
                box.row_ids,
                box.role,
                box.rng,
                box.allocation,
                *box.packet.values(),
            )
        ):
            raise ValueError("masked statistical state is unsupported")
        # Fitted subgroup counts are integers. NumPy mixed comparisons
        # can round both operands before comparing them.
        count = np.asarray(box.packet.get("count"))
        if count.ndim != 1:
            raise ValueError("expected a vector of statistical subgroup counts")
        if np.asarray(box.packet.get("total")).ndim != 1:
            raise ValueError("expected a vector of statistical row totals")
        if count.dtype.kind in "iu" and any(
            int(float(n)) != int(n) for n in count
        ):
            raise ValueError("unrepresentable statistical subgroup count")


def _group_sums(groups, values, size):
    """Compensate each nonempty group independently, even after mixing."""
    order = np.argsort(groups, kind="stable")
    ordered = values[order]
    ends = np.cumsum(np.bincount(groups, minlength=size))
    result = np.empty(size)
    start = 0
    for i, end in enumerate(ends):
        result[i] = fsum(ordered[start:end])
        start = end
    return result


def _gamma(operations):
    """Relative error bound for a chain of rounded binary64 operations."""
    product = operations * (np.finfo(float).eps / 2)
    return product / (1 - product)


def _check_row_inventories(layout, i, box, nodes):
    """Check each cached row against the physical nodes at one boundary."""
    packet = layout.packets[i]
    active = layout.indices[i]
    groups = packet["edge_group"][active // 2]
    rows = packet["row"][groups].astype(np.intp, copy=False)
    size = len(box.weight)
    terms = np.bincount(rows[layout.node_index[i]], minlength=size)
    # For n evolved endpoints each path has at most n-1 additions and
    # two products (weight and mass). Allow both paths and final fsum.
    # Keep the 16-epsilon floor for roundoff in decoding compact fits.
    bound = np.maximum(16 * np.finfo(float).eps, _gamma(2 * terms + 3))
    counts = nodes.population[i, : len(active)]
    for key, material, lane in (
        ("water", "water", layout.water_index),
        ("total", "dry", 1 - layout.water_index),
    ):
        # The cache applies row weight last. A per-unit product can
        # underflow there even when the physical inventory is normal.
        mass = nodes.masses[i, : len(active), lane]
        # Both paths can round the same subnormal products before
        # summation. The relative error bound requires no underflow.
        with np.errstate(under="raise"):
            products = counts * mass
        physical = _group_sums(rows, products, size)
        cached = box.weight * box.packet[key]
        if (
            np.any((mass > 0) & (products == 0))
            or not np.isfinite((physical, cached)).all()
            or np.any(np.abs(physical - cached) > bound * physical)
        ):
            raise ValueError(
                f"statistical {material} inventory disagrees with nodes"
            )
    return rows, terms


def _check_layout(
    layout: StatisticalCondensationLayout, nodes: ParticleData
) -> None:
    """Check physical counts and inventories before advancing the nodes."""
    # Individual rows can be finite while their cell total overflows.
    with np.errstate(over="ignore"):
        if not np.isfinite(layout.template.population.sum(axis=1)).all():
            raise ValueError("unrepresentable statistical cell count")
    for i, box in enumerate(layout.template.boxes):
        packet = layout.packets[i]
        # A valid compact fit can have too little weight for its flanks.
        packet_ops.validate_physical_multiplicities(packet, box.weight)
        active = layout.indices[i]
        groups = packet["edge_group"][active // 2].astype(np.intp, copy=False)
        expected = box.weight[box.packet["row"]] * box.packet["count"]
        actual = _group_sums(
            groups, nodes.population[i, : len(active)], len(expected)
        )
        # The packet sums flanks, the layout first sums coincident ends.
        # Each reduction of n live terms takes at most n-1 additions and
        # one weight product per path. Allow both paths and final fsum.
        endpoints = np.bincount(
            groups[layout.node_index[i]], minlength=len(expected)
        )
        bound = np.maximum(16 * np.finfo(float).eps, _gamma(2 * endpoints + 1))
        if np.any(np.abs(actual - expected) > bound * expected):
            raise ValueError("unrepresentable statistical node counts")
        _check_row_inventories(layout, i, box, nodes)


def _check_endpoints(layout, i, restored, advanced):
    """Require the actual solved masses at every positive endpoint."""
    packet = layout.packets[i]
    # An unchanged fit keeps its original decoder instead of a shape.
    # The layout already represents that decoder in canonical lane order.
    if "node_mass" not in restored:
        original = layout.template.boxes[i].packet
        if restored.keys() != original.keys() or any(
            not np.array_equal(restored[key], original[key]) for key in original
        ):
            raise ValueError("statistical decoder changed")
        restored = packet
    if any(
        not np.array_equal(restored[key], packet[key])
        for key in ("node_count", "edge_group", "row")
    ):
        raise ValueError("statistical endpoint ownership changed")
    live = packet["node_count"] > 0
    expected = advanced[layout.node_index[i]]
    if layout.water_index == 0:
        expected = expected[:, ::-1]
    if not np.array_equal(restored["node_mass"][live], expected):
        raise ValueError("statistical endpoint masses disagree with solver")


def _check_water(before, after, gain, terms):
    """Bound rounding of cached totals separately from endpoint storage."""
    # Each cache path sums n nonnegative terms with at most n-1 adds and
    # two products (endpoint and row weights). The solver groups counts
    # before weighting the member difference. Allow both paths, the
    # subtraction, compensated sum and final residual. The absolute gains
    # are bounded by the sum of the two inventories even under cancellation.
    error = _gamma(2 * terms + 6)
    allowance = np.maximum(
        64 * np.finfo(float).eps * np.maximum(before, after),
        error * before + error * after,
    )
    if not np.isfinite((before, after, gain)).all() or np.any(
        np.abs((after - before) - gain) > allowance
    ):
        raise ValueError("statistical water inventory disagrees with transfer")


def _check_restore(
    layout: StatisticalCondensationLayout,
    nodes: ParticleData,
    trial: HostIntervalTrial,
    restored: StatisticalParticleData,
) -> None:
    """Reconcile individual rows and the cell total before publication."""
    opening = layout.template
    lane = layout.water_index
    gain = nodes.population * (
        trial.particles.masses[..., lane] - nodes.masses[..., lane]
    )
    cell_terms = np.zeros(opening.n_boxes)
    for i, (old, new) in enumerate(
        zip(opening.boxes, restored.boxes, strict=True)
    ):
        # Map only live nodes. Their physical counts already include the
        # row weight. Applying that weight again would change the transfer.
        active = layout.indices[i]
        _check_endpoints(layout, i, new.packet, trial.particles.masses[i])
        rows, terms = _check_row_inventories(layout, i, new, trial.particles)
        by_row = _group_sums(rows, gain[i, : len(active)], len(old.weight))
        cell_terms[i] = terms.sum()
        if fsum(gain[i, : len(active)]) != -trial.vapor_kg[i]:
            raise ValueError("statistical node gains disagree with vapor")
        if not np.isclose(
            new.clock - old.clock,
            trial.end_s - trial.start_s,
            rtol=1e-9,
            atol=0,
        ):
            raise ValueError("unresolvable statistical clock increment")
        if not np.array_equal(old.packet["count"], new.packet["count"]):
            raise ValueError("statistical subgroup count changed")
        if not np.allclose(
            old.weight * old.packet["total"],
            new.weight * new.packet["total"],
            rtol=16 * np.finfo(float).eps,
            atol=0,
        ):
            raise ValueError("statistical dry inventory changed")
        _check_water(
            old.weight * old.packet["water"],
            new.weight * new.packet["water"],
            by_row,
            terms,
        )
    if not np.array_equal(opening.population, restored.population):
        raise ValueError("invalid restored statistical row counts")
    _check_water(
        opening.water_mass_inventory,
        restored.water_mass_inventory,
        -trial.vapor_kg,
        cell_terms,
    )


def advance_statistical_host_interval(
    state: Aerosol[StatisticalParticleData],
    forcing: IntervalForcing,
    *,
    epoch: int,
    time_s: float,
    process: WaterParcel,
    controls: IntervalControls,
) -> StatisticalHostIntervalTrial:
    """Propose one independent NumPy CPU interval after host transport.

    Args:
        state: Borrowed post-transport statistical particles, gas and air.
            Physical box IDs must match the forcing cell IDs in order.
            Each neutral member needs one dry core and may carry water.
        forcing: Blank air knots starting at the opening air state. Keep
            represented volume (m³) and dry density (kg/m³) fixed per cell.
        epoch: Host epoch matching the forcing.
        time_s: Opening host time (s). Each local box clock advances by
            the elapsed duration from its own starting value.
        process: Warm water binding with the fitted dry density (kg/m³).
            The liquid lane selects the water index for solver nodes.
        controls: Host interval endpoint (s), stepping and resource limits.

    Returns:
        Detached particles and signed vapor (kg) and heat (J) per cell.
        Adopt the particles and add both transfers once to the blank air
        endpoint on acceptance. Discard the proposal on veto. No caller
        state changes on success or failure.

    Raises:
        ValueError: Invalid inputs or unrepresentable statistical result.
        IntervalFailure: The native host solver failed in any cell.
    """
    _check_opening(state)
    if not isinstance(process, WaterParcel):
        raise ValueError("require a WaterParcel")
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            layout, nodes = StatisticalCondensationLayout.from_particles(
                state.particles, water_index=process.liquid_lane
            )
            _check_layout(layout, nodes)
            batch = ParcelBatch(
                state=Aerosol(
                    particles=nodes,
                    gas=state.gas,
                    environment=state.environment,
                ),
                epoch=epoch,
                time_s=time_s,
                cell_id=np.asarray(state.particles.box_ids, dtype=np.int64),
                occupied=nodes.population > 0,
                class_id=np.broadcast_to(
                    np.arange(nodes.n_particles, dtype=np.int64),
                    nodes.population.shape,
                ),
            )
            trial = advance_host_interval(
                batch, forcing, process=process, controls=controls
            )
            restored = layout.restore(
                trial.particles,
                trial.end_s - trial.start_s,
                allow_retirement=False,
            )
            _check_restore(layout, nodes, trial, restored)
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError(
            "statistical interval outside numerical range"
        ) from exc
    return StatisticalHostIntervalTrial(
        trial.start_s,
        trial.end_s,
        trial.cell_id,
        restored,
        trial.vapor_kg,
        trial.heat_net_J,
    )
