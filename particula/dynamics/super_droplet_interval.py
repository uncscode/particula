"""Warm growth followed by single Brownian collection on the NumPy CPU.

Use the parcel water law and the native unit-efficiency Fuchs kernel with
a uniform matching of distinct slots (Shima et al., 2009, §5.1.3,
https://doi.org/10.1002/qj.441). Each pair can collect at most once.
"""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from particula import _cpu_batch
from particula.aerosol import Aerosol
from particula.dynamics._forced_parcel import _carried
from particula.dynamics.coagulation.particle_resolved_step import (
    _super_droplet_brownian,
)
from particula.dynamics.forced_parcel import (
    HostIntervalTrial,
    IntervalControls,
    IntervalForcing,
    ParcelBatch,
    WaterParcel,
    advance_host_interval,
)

__all__ = ["SuperDropletTrial", "advance_super_droplet_interval"]


@dataclass(frozen=True)
class SuperDropletTrial(HostIntervalTrial):
    """Combined particles and stream continuations for one proposed interval.

    The inherited transfers are signed totals to the air in kg of vapor
    and J of heat per cell from start_s through end_s. Both occupied and
    class_id index (box, slot). IDs label occupied slots, not ancestry.
    Both halves of a split retain their respective slot IDs. Free slots
    have ID zero, which is also valid for an occupied slot. rng_by_cell
    holds a detached NumPy generator per cell ID, including empty cells.
    """

    occupied: NDArray[np.bool_]
    class_id: NDArray[np.int64]
    rng_by_cell: dict[int, np.random.Generator]


def _stage_streams(cell_id, rng_by_cell):
    """Reject shared streams and custom generators before copying state."""
    if (
        type(rng_by_cell) is not dict
        or any(type(k) not in (int, np.int64) for k in rng_by_cell)
        or set(rng_by_cell) != set(map(int, cell_id))
    ):
        raise ValueError("expected one generator per cell ID")
    supported = (
        np.random.PCG64,
        np.random.PCG64DXSM,
        np.random.Philox,
        np.random.SFC64,
        np.random.MT19937,
    )
    seen = set()
    staged = {}
    for key, rng in rng_by_cell.items():
        if (
            type(rng) is not np.random.Generator
            or type(rng.bit_generator) not in supported
        ):
            raise TypeError("expected a built-in NumPy generator")
        if id(rng.bit_generator) in seen:
            raise ValueError("cells cannot share a bit generator")
        seen.add(id(rng.bit_generator))
        staged[int(key)] = deepcopy(rng)
    return staged


def advance_super_droplet_interval(
    batch: ParcelBatch,
    forcing: IntervalForcing,
    *,
    process: WaterParcel,
    controls: IntervalControls,
    rng_by_cell: dict[int, np.random.Generator],
) -> SuperDropletTrial:
    """Propose warm growth then Brownian collection after host transport.

    Advance the entire batch with advance_host_interval. Freeze each cell's
    resulting particles, temperature and pressure for one collection pass
    over the same duration. Collection changes neither vapor nor heat.

    Args:
        batch: Neutral particle_resolved slots with dry core and water in kg
            per member, integral counts below 2**53 and event_state=None.
        forcing: Blank air history from the post-transport state, with fixed
            dry density and represented volume per cell.
        process: Water binding for 273.15–308.15 K and wet radii at most
            30 µm, including collection products.
        controls: Interval endpoint and growth controls. Disabling phase
            exchange still runs collection.
        rng_by_cell: One independent NumPy Generator per cell ID (int or
            int64), using a built-in bit generator.

    Returns:
        Detached proposal. On acceptance adopt particles, IDs, occupancy
        and streams together and apply the transfers to the blank endpoint
        once. Discard on veto. Caller state and streams are never advanced.

    Raises:
        ValueError: Invalid inputs, unsupported products or collection
            probabilities outside native admission or ticket resolution.
        TypeError: Unsupported random generator.
        IntervalFailure: Growth failed anywhere in the batch.
        ArithmeticError: Unrepresentable or inconsistent collection.
    """
    if (
        not isinstance(batch, ParcelBatch)
        or batch.state.particles.distribution_type != "particle_resolved"
    ):
        raise ValueError("expected particle_resolved super-droplets")
    counts = batch.state.particles.population
    if np.any(counts >= 2**53) or np.any(counts != np.floor(counts)):
        raise ValueError("slot counts must be exact integers below 2**53")
    growth = advance_host_interval(
        batch, forcing, process=process, controls=controls
    )
    streams = _stage_streams(growth.cell_id, rng_by_cell)
    # Reconstruct the published endpoint, including all forcing knots and
    # accepted growth steps. Only the particles in the box views are used.
    temperature = forcing.temperature[-1] + growth.heat_net_J / (
        forcing.dry_mass * process.cp
    )
    q = forcing.q[-1] + growth.vapor_kg / forcing.dry_mass
    pressure = forcing.density[0] * (process.rd + process.rv * q) * temperature
    staged = Aerosol(
        particles=growth.particles,
        gas=batch.state.gas,
        environment=batch.state.environment,
    )
    for box, cell in enumerate(growth.cell_id):
        particles = _cpu_batch.box_view(staged, box).particles
        result = _super_droplet_brownian._propose_brownian(
            particles,
            temperature=temperature[box],
            pressure=pressure[box],
            h=growth.end_s - growth.start_s,
            rng=streams[int(cell)],
            certificate="grouped",
            ceiling=1.0,
        )
        particles.masses[:] = result.particle.masses
        particles.population[:] = result.particle.population
        particles.charge[:] = result.particle.charge
        # A valid pair can produce a drop outside the warm growth domain.
        _carried(staged, process, box)

    occupied = growth.particles.population > 0
    return SuperDropletTrial(
        start_s=growth.start_s,
        end_s=growth.end_s,
        cell_id=growth.cell_id,
        particles=growth.particles,
        vapor_kg=growth.vapor_kg,
        heat_net_J=growth.heat_net_J,
        occupied=occupied,
        class_id=np.where(occupied, batch.class_id, 0),
        rng_by_cell=streams,
    )
