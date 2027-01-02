"""Propose warm water exchange on transported statistical particles.

The native statistical layout owns quadrature and restoration. The NumPy
host interval owns the κ-Köhler growth law, integration and air feedback.
"""

from dataclasses import dataclass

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
        if count.dtype.kind in "iu" and any(
            int(float(n)) != int(n) for n in count
        ):
            raise ValueError("unrepresentable statistical subgroup count")


def _check_counts(
    layout: StatisticalCondensationLayout, nodes: ParticleData
) -> None:
    """Check physical counts after flank splitting and node grouping."""
    # Individual rows can be finite while their cell total overflows.
    with np.errstate(over="ignore"):
        if not np.isfinite(layout.template.population.sum(axis=1)).all():
            raise ValueError("unrepresentable statistical cell count")
    for i, box in enumerate(layout.template.boxes):
        packet = layout.packets[i]
        # A valid compact fit can have too little weight for its flanks.
        packet_ops.validate_physical_multiplicities(packet, box.weight)
        active = layout.indices[i]
        groups = packet["edge_group"][active // 2]
        expected = box.weight[box.packet["row"]] * box.packet["count"]
        actual = np.bincount(
            groups,
            weights=nodes.population[i, : len(active)],
            minlength=len(expected),
        )
        if not np.allclose(
            actual, expected, rtol=16 * np.finfo(float).eps, atol=0
        ):
            raise ValueError("unrepresentable statistical node counts")


def _check_water(before, after, gain):
    """Check liquid storage independently of the much larger air reservoir."""
    # Subtracting two inventories incurs rounding on both operands. Never
    # let that allowance hide a transfer lost entirely or reversed in storage.
    scale = np.maximum(before, after)
    if (
        not np.isfinite((before, after, gain)).all()
        or np.any(np.sign(after - before) != np.sign(gain))
        or np.any(
            np.abs((after - before) - gain) > 64 * np.finfo(float).eps * scale
        )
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
    for i, (old, new) in enumerate(
        zip(opening.boxes, restored.boxes, strict=True)
    ):
        # Map only live nodes. Their physical counts already include the
        # row weight. Applying that weight again would change the transfer.
        packet = layout.packets[i]
        active = layout.indices[i]
        rows = packet["row"][packet["edge_group"][active // 2]]
        by_row = np.bincount(
            rows, weights=gain[i, : len(active)], minlength=len(old.weight)
        )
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
        )
    if not np.array_equal(opening.population, restored.population):
        raise ValueError("invalid restored statistical row counts")
    _check_water(
        opening.water_mass_inventory,
        restored.water_mass_inventory,
        -trial.vapor_kg,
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
            _check_counts(layout, nodes)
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
