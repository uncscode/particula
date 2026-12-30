"""Column shortwave heating of air boxes containing statistical particles."""

from typing import NamedTuple

import numpy as np

from particula._citation_guard import seen_marks
from particula.dynamics import _parcel_citations as evidence
from particula.optics.column import SpectralColumn
from particula.optics.radiative_transfer import ShortwaveFlux, solve_shortwave
from particula.optics.state import population_optics
from particula.particles.statistical_particle_data import (
    StatisticalParticleData,
)


class StatisticalHeating(NamedTuple):
    """Top-first fluxes and air heating in the original physical box order.

    Attributes:
        flux: Spectral flux at each interface in W m⁻² m⁻¹.
        power_density: Absorption in W/m³ by box.
        temperature_rate: Air temperature tendency in K/s by box.
    """

    flux: ShortwaveFlux
    power_density: np.ndarray
    temperature_rate: np.ndarray


@evidence.accepted("population_optics", "solve_shortwave")
def get_statistical_heating(
    particles,
    config,
    sun,
    surface,
    *,
    interface_height,
    layer_box_ids,
    heat_capacity,
    core_material=None,
    statistical_quadrature="rank",
    streams=8,
):
    """Return aerosol shortwave heating assuming local transfer to air.

    Each box represents one uniform layer. The net downward flux lost across
    that layer heats its air. No individual temperatures or evaporative
    response are inferred. This CPU calculation leaves the snapshot unchanged.

    Args:
        particles: Statistical particle data for the column.
        config: OpticalConfig for the wet aerosol, water last.
        sun: SolarInput on the same spectral grid as the aerosol.
        surface: Lower boundary on that grid.
        interface_height: Descending interface heights (m), length boxes + 1.
        layer_box_ids: Permutation of physical box IDs, top first.
        heat_capacity: Air heat capacity per volume (J m⁻³ K⁻¹), common or
            per box in particle storage order.
        core_material: Optional dry core material index.
        statistical_quadrature: Use rank or subgroup optical integration.
        streams: Angular ordinates per hemisphere for solve_shortwave.

    Returns:
        StatisticalHeating. Multiply the rate by the forcing interval (s)
        to obtain the explicit temperature increment (K) for each box.
    """
    if not isinstance(particles, StatisticalParticleData):
        raise TypeError("statistical heating requires statistical particles")
    ids = tuple(layer_box_ids)
    if (
        len(ids) != particles.n_boxes
        or any(
            not isinstance(box, (int, np.integer)) or isinstance(box, bool)
            for box in ids
        )
        or set(ids) != set(particles.box_ids)
    ):
        raise ValueError("each physical box must supply exactly one layer")
    if np.iscomplexobj(heat_capacity):
        raise ValueError("heat capacity must be real")
    capacity = np.broadcast_to(
        np.asarray(heat_capacity, dtype=float), (particles.n_boxes,)
    )
    if not np.all(np.isfinite(capacity) & (capacity > 0)):
        raise ValueError("heat capacity must be finite and positive")
    positions = {box: index for index, box in enumerate(particles.box_ids)}
    order = np.array([positions[box] for box in ids])
    population = population_optics(
        particles,
        config,
        core_material=core_material,
        statistical_quadrature=statistical_quadrature,
    )
    column = SpectralColumn.from_population(
        config.wavelength,
        interface_height,
        population,
        box_indices=order,
    )
    flux = solve_shortwave(column, sun, surface, streams=streams)
    depth = -np.diff(column.interface_height_m)
    power = np.empty_like(capacity)
    absorbed = flux.absorption
    power[order] = flux.integrate(absorbed) / depth
    rate = power / capacity
    if not np.all(np.isfinite(rate)):
        raise FloatingPointError("unresolved layer heating rate")
    # A conservative band can leave a positive flux residual at roundoff.
    # Require an absorbing population in the same illuminated layer and band.
    if seen_marks() is not None and np.any(
        (power[order, None] > 0)
        & (absorbed > 0)
        & (population.absorption[order] > 0)
        & (column.single_scattering_albedo < 1)
        & (column.optical_depth > 0)
    ):
        evidence.record("heating.layer")
    return StatisticalHeating(flux, power, rate)
