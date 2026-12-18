"""Compare initial statistical Brownian number loss with distinct pairs."""

from math import pi

import numpy as np
from finite_box import kernel
from particula import Aerosol
from particula.dynamics import BrownianCoagulationStrategy, Coagulation
from particula.dynamics.coagulation.statistical_coagulation import (
    StatisticalCoagulationLayout,
)
from particula.gas import EnvironmentData, GasData
from particula.particles import (
    StatisticalParticleData,
    create_resolved_particle_data,
)

MASS = 4 * pi / 3 * 1400 * 1e-24
V = 8192 / 1e13


def loss(sizes, counts, groups):
    """Sum corrected ordered hazards, then divide by two."""
    totals = np.bincount(groups, weights=counts)
    return sum(
        kernel(a, b)
        * counts[i]
        * counts[j]
        * (1 - (groups[i] == groups[j]) / totals[groups[i]])
        for i, a in enumerate(sizes)
        for j, b in enumerate(sizes)
    ) / (2 * V)


def within(packet, counts):
    """Return the second moment discarded by taking each flank mean."""
    weights = packet["node_count"]
    mean = weights[:, 1] / weights.sum(axis=1)
    # For any normalized linear density E[t(1-t)] = 1/6. A point has
    # no internal spread, including when one endpoint has zero weight.
    variance = np.where(
        (weights > 0).all(axis=1), mean * (1 - mean) - 1 / 6, 0.0
    )
    sizes = packet["node_mass"].sum(axis=2) / MASS
    return counts @ (variance * (sizes[:, 1] - sizes[:, 0]) ** 2)


def run(spread, capacity):
    """Fit two monodisperse modes or a separate narrow spread around each."""
    factors = np.linspace(0.8, 1.2, 16) if spread else np.ones(1)
    masses = MASS * np.vstack(
        [np.outer(factors, [1.0, 0.0]), np.outer(factors, [0.0, 8.0])]
    )
    counts = np.full(len(masses), 8192.0 / len(masses))
    resolved = create_resolved_particle_data(
        masses=masses,
        population=counts,
        density=[1400.0, 1400.0],
        volume=V,
    )
    fit = StatisticalParticleData.from_resolved(
        resolved,
        species=("A", "B"),
        capacity=capacity,
        buffer_capacity=4,
    )
    aerosol = Aerosol(
        particles=fit,
        gas=GasData(
            name=["air"],
            molar_mass=[0.029],
            concentration=[[0.0]],
            partitioning=[False],
        ),
        environment=EnvironmentData(
            temperature=[293.0], pressure=[101325.0], saturation_ratio=[[0.0]]
        ),
    )
    sizes = masses.sum(axis=1) / MASS
    reference = loss(sizes, counts, np.arange(len(counts)))
    truth = counts @ sizes**2
    fitted = None
    for intervals in (1, 2, 4, 8):
        layout = StatisticalCoagulationLayout.from_particles(
            fit, flank_intervals=intervals
        )
        mass, n, charge, group = layout.box_arrays(0)
        np.testing.assert_allclose(n @ mass[:, :2], counts @ masses, rtol=1e-12)
        np.testing.assert_allclose(n.sum(), 8192, rtol=1e-12)
        if charge.any() or mass[:, 2].any():
            raise ArithmeticError("unexpected charge or water")
        rate = (
            -V
            * Coagulation(
                BrownianCoagulationStrategy("particle_resolved"),
                statistical_sampler="full_pairs",
                statistical_flank_intervals=intervals,
            ).rate(aerosol)[0]
        )
        approx = mass.sum(axis=1) / MASS
        np.testing.assert_allclose(rate, loss(approx, n, group), rtol=1e-12)
        moment = n @ approx**2
        discarded = within(layout.packets[0], n)
        if fitted is None:
            fitted = moment + discarded
        np.testing.assert_allclose(moment + discarded, fitted, rtol=1e-13)
        if capacity >= len(counts):
            np.testing.assert_allclose(rate, reference, rtol=1e-12)
        yield (
            "spread" if spread else "G2",
            capacity,
            intervals,
            len(n),
            len(n) * (len(n) + 1) // 2,
            reference,
            rate,
            rate / reference - 1,
            fitted / truth - 1,
            -discarded / truth,
            moment / truth - 1,
        )
