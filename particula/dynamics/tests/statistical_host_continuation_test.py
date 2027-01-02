"""Accepted host intervals in steady haze and a closed two-cell exchange."""

from dataclasses import replace
from math import fsum

import numpy as np
import pytest
from particula import Aerosol
from particula.dynamics.condensation.statistical_condensation import (
    StatisticalCondensationLayout,
)
from particula.dynamics.forced_parcel import (
    IntervalControls,
    IntervalForcing,
    ParcelBatch,
    WaterParcel,
    advance_host_interval,
)
from particula.dynamics.statistical_host import (
    advance_statistical_host_interval,
)
from particula.dynamics.tests.forced_interval_test import _saturation
from particula.gas import EnvironmentData, GasData
from particula.particles import (
    ParticleData,
    StatisticalParticleData,
    StatisticalParticleTransport,
)

_WATER = WaterParcel(
    kappa=0.5,
    dry_density=1500.0,
    dry_lane=0,
    liquid_lane=1,
    gas_names=("water",),
    vapor_lane=0,
    rd=287.0,
    rv=461.505,
    cp=1004.5,
)


def _fit(masses, counts, volume):
    resolved = ParticleData(
        masses=masses,
        population=counts,
        charge=np.zeros_like(counts),
        density=np.array([1500.0, 1000.0]),
        volume=volume,
        distribution_type="particle_resolved",
    )
    return StatisticalParticleData.from_resolved(
        resolved,
        species=("salt",),
        water_index=1,
        capacity=4,
        buffer_capacity=1,
    )


def _grow(particles, t, q, start, dt, epoch):
    """Compare against direct nodes, then apply both transfers once."""
    pressure = (_WATER.rd + _WATER.rv * q) * t
    rh = q * _WATER.rv * t / _saturation(t)
    gas = GasData(
        name=["water"],
        molar_mass=np.array([0.01801528]),
        concentration=q[:, None],
        partitioning=np.array([True]),
    )
    air = EnvironmentData(t, pressure, rh[:, None])
    forcing = IntervalForcing(
        epoch=epoch,
        cell_id=np.array(particles.box_ids, dtype=np.int64),
        volume=particles.volume,
        dry_mass=particles.volume.copy(),
        time_s=np.array([start, start + dt]),
        temperature=np.stack([t, t]),
        q=np.stack([q, q]),
        density=np.ones((2, len(t))),
        pressure=np.stack([pressure, pressure]),
    )
    controls = IntervalControls(end_s=start + dt, max_step_s=dt / 5)
    trial = advance_statistical_host_interval(
        Aerosol(particles=particles, gas=gas, environment=air),
        forcing,
        epoch=epoch,
        time_s=start,
        process=_WATER,
        controls=controls,
    )
    layout, nodes = StatisticalCondensationLayout.from_particles(particles)
    direct = advance_host_interval(
        ParcelBatch(
            state=Aerosol(particles=nodes, gas=gas, environment=air),
            epoch=epoch,
            time_s=start,
            cell_id=forcing.cell_id,
            occupied=nodes.population > 0,
            class_id=np.broadcast_to(
                np.arange(nodes.n_particles, dtype=np.int64),
                nodes.population.shape,
            ),
        ),
        forcing,
        process=_WATER,
        controls=controls,
    )
    np.testing.assert_array_equal(trial.vapor_kg, direct.vapor_kg)
    np.testing.assert_array_equal(trial.heat_net_J, direct.heat_net_J)
    np.testing.assert_array_equal(
        trial.particles.population, particles.population
    )
    np.testing.assert_array_equal(
        trial.particles.species_mass_inventory, particles.species_mass_inventory
    )
    expected = layout.restore(
        direct.particles, trial.end_s - start, allow_retirement=False
    )
    for old, actual, reference in zip(
        particles.boxes, trial.particles.boxes, expected.boxes, strict=True
    ):
        np.testing.assert_array_equal(
            actual.packet["node_mass"], reference.packet["node_mass"]
        )
        np.testing.assert_array_equal(
            actual.packet["node_count"], reference.packet["node_count"]
        )
        np.testing.assert_array_equal(actual.rng, old.rng)
    assert trial.particles.box_ids == particles.box_ids
    return (
        trial,
        t + trial.heat_net_J / (_WATER.cp * forcing.dry_mass),
        q + trial.vapor_kg / forcing.dry_mass,
    )


@pytest.mark.parametrize("dt", [0.05, 0.1, 0.5])
def test_steady_haze(dt):
    """A real node increment can disappear in rounded cell inventories."""
    core = np.tile(
        4 / 3 * np.pi * 1500 * np.array([60e-9, 90e-9, 120e-9, 180e-9]) ** 3,
        (12, 1),
    )
    rh = np.linspace(0.5, 0.9, 12)
    particles = _fit(
        np.stack([core, core / 3 * (rh / (1 - rh))[:, None]], axis=2),
        np.full_like(core, 1e6),
        np.ones(12),
    )
    t = np.full(12, 289.0)
    q = rh * _saturation(t) / (_WATER.rv * t)
    start = 0.0
    initial = particles.water_mass_inventory
    transfers = []
    for epoch in range(1, 5):
        trial, t, q = _grow(particles, t, q, start, dt, epoch)
        transfers.append(trial.vapor_kg)
        particles, start = trial.particles, trial.end_s
        np.testing.assert_allclose(
            particles.water_mass_inventory,
            initial - np.sum(transfers, axis=0),
            rtol=2e-15,
            atol=0,
        )


def _exchange(particles, donor, fraction):
    pair = StatisticalParticleTransport.from_populations(
        particles, particles, boxes=(0, 1)
    )
    pair.exchange(donor=donor, fraction=fraction)
    return replace(
        particles,
        boxes=tuple(pair.to_statistical_particles(i).boxes[0] for i in (0, 1)),
    )


def test_repeated_mixing():
    """Distinct histories accumulate when the two cells exchange every step."""
    particles = _fit(
        np.array([[[5e-17, 4e-15]], [[0.0, 0.0]]]),
        np.array([[2.5], [0.0]]),
        np.array([2.5e-8, 5e-8]),
    )
    particles = _exchange(replace(particles, box_ids=(17, 3)), 0, 0.25)
    t, q = np.full(2, 289.0), np.array([0.010, 0.014])
    start = 0.0
    vapor = []
    for epoch in range(1, 11):
        trial, t, q = _grow(particles, t, q, start, 0.002, epoch)
        vapor.extend(trial.vapor_kg)
        particles, start = trial.particles, trial.end_s
        weights, dry, liquid = [], [], []
        for box in particles.boxes:
            count = box.packet["node_count"]
            mass = box.packet["node_mass"]
            weights.extend(count.ravel())
            dry.extend((count * mass[..., 0]).ravel())
            liquid.extend((count * mass[..., 1]).ravel())
        # The full network includes rounding in the intervening transport
        # steps. Each growth interval separately preserves exact counts.
        np.testing.assert_allclose(
            [fsum(weights), fsum(dry), fsum(liquid) + fsum(vapor)],
            [2.5, 2.5 * 5e-17, 2.5 * 4e-15],
            rtol=5e-14,
            atol=0,
        )
        if epoch < 10:
            particles = _exchange(_exchange(particles, 0, 0.1), 1, 0.1)
