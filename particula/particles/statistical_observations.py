"""Deterministic observations of fitted and evolved statistical particles."""

import numpy as np

from particula.particles._statistical.packet_ops import get_diameter_bin_counts
from particula.particles.statistical_particle_data import (
    StatisticalParticleData,
)


def get_observation_nodes(particles, *, quadrature="rank"):
    """Build detached, weighted integration nodes without consuming any RNG.

    Args:
        particles: Statistical population including active buffer rows.
        quadrature: Use rank for all stored chemistry ranks or subgroup for
            a cheaper mean within each subgroup.

    Returns:
        ParticleData with extensive counts, native volumes (m³), and masses
        (kg per member) in dry species order followed by liquid water.
        Padded nodes have zero population. Nodes have no persistent identity.

    Raises:
        ValueError: If the population or quadrature is invalid.
    """
    from particula.dynamics.condensation.statistical_condensation import (
        StatisticalCondensationLayout,
    )

    if not isinstance(particles, StatisticalParticleData):
        raise TypeError("observations require statistical particles")
    if quadrature not in ("rank", "subgroup"):
        raise ValueError("choose rank or subgroup observation quadrature")
    _, nodes = StatisticalCondensationLayout.from_particles(
        particles, quadrature=quadrature
    )
    return nodes


def get_counter_response(particles, diameter, efficiency, *, flow):
    """Integrate a counter's piecewise constant dry diameter response.

    Args:
        particles: Fitted or evolved statistical particles.
        diameter: Increasing, nonnegative bin edges (m). Bins include the
            right edge and exclude the left. Outside this range response
            is zero.
        efficiency: Detection probabilities by channel and bin. A single
            vector defines one channel.
        flow: Positive sampled air volume per second (m³/s), common or per box.

    Returns:
        Expected count rates (s⁻¹), shape (box, channel). This linear model
        excludes coincidence, counting noise and inlet losses unless the
        losses are included in the supplied response.
    """
    if not isinstance(particles, StatisticalParticleData):
        raise TypeError("counter response requires statistical particles")
    particles.validate_representation()
    if any(np.iscomplexobj(x) for x in (diameter, efficiency, flow)):
        raise ValueError("counter inputs must be real")
    edges = np.asarray(diameter, dtype=float)
    response = np.asarray(efficiency, dtype=float)
    rate = np.broadcast_to(np.asarray(flow, dtype=float), (particles.n_boxes,))
    if (
        edges.ndim != 1
        or edges.size < 2
        or not np.all(np.isfinite(edges) & (edges >= 0))
        or not np.all(np.diff(edges) > 0)
        or response.ndim not in (1, 2)
        or not response.size
        or response.shape[-1] != edges.size - 1
        or not np.all((response >= 0) & (response <= 1))
        or not np.all(np.isfinite(rate) & (rate > 0))
    ):
        raise ValueError("invalid diameter edges, detection efficiency or flow")
    bins = np.stack(
        [
            get_diameter_bin_counts(box.packet, edges, box.weight)
            for box in particles.boxes
        ]
    )
    return (bins @ np.atleast_2d(response).T) * (rate / particles.volume)[
        :, None
    ]
