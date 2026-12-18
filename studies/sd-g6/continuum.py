"""Opt-in constant-kernel control for the native PMF and PDF steps."""

from math import gamma, pi

import numpy as np
from particula.dynamics import BrownianCoagulationStrategy
from particula.particles import ParticleData

K = 2.5e-15  # m^3/s
N0 = 1e13  # m^-3
R = 15e-9  # radius at the mean initial particle volume, m
V0 = 4 * pi * R**3 / 3


class Constant(BrownianCoagulationStrategy):
    """Replace the pair kernel and keep the native grid operators."""

    def kernel(self, particle, temperature, pressure, **kwargs):
        """Return a constant symmetric matrix in m^3/s."""
        return np.full((particle.n_particles, particle.n_particles), K)


def exact(seconds):
    """Number, area, volume and volume squared per m^3 of air."""
    scale = 1 + seconds * K * N0 / 2
    return np.array(
        [
            N0 / scale,
            N0 * 4 * pi * R**2 * gamma(5 / 3) / scale ** (1 / 3),
            N0 * V0,
            2 * N0 * V0**2 * scale,
        ]
    )


def run(kind, resolution, upper, steps):
    """Use midpoint counts for the PMF and per-metre samples for the PDF."""
    x = (np.arange(int(upper * resolution)) + 0.5) / resolution
    radius = R * x
    volume = V0 * x**3
    pdf = kind == "continuous_pdf"
    density = 3 * N0 * x**2 * np.exp(-(x**3)) / R
    population = density if pdf else density * R / resolution
    particles = ParticleData(
        masses=(1400 * volume[None, :, None]) * np.array([1 / 9, 8 / 9]),
        population=population[None, :].copy(),
        charge=np.zeros((1, len(x))),
        density=np.array([1400.0, 1400.0]),
        volume=np.array([1.0]),
        distribution_type=kind,
        radius_grid=radius if pdf else None,
    )
    strategy = Constant(kind)
    moments = np.array([np.ones_like(x), 4 * pi * radius**2, volume, volume**2])
    for i in range(steps + 1):
        if i:
            strategy.step(particles, 293.0, 101325.0, 40 / steps)
        if i not in (0, steps // 2, steps):
            continue
        time = i * 40 // steps
        values = moments * particles.population[0]
        actual = np.trapezoid(values, x=radius) if pdf else values.sum(axis=1)
        np.testing.assert_allclose(
            actual[0], particles.number_density[0], rtol=1e-13
        )
        np.testing.assert_allclose(
            actual[2] * 1400 * np.array([1 / 9, 8 / 9]),
            particles.species_mass_density[0],
            rtol=1e-13,
        )
        yield (
            kind,
            resolution,
            upper,
            steps,
            time,
            *actual,
            *(actual / exact(time) - 1),
        )
