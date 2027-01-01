"""Wet-mass routing of prepared statistical snapshots at fixed row capacity."""

import numpy as np
import pytest
import warp as wp

from particula.dynamics import Dilution, DilutionStrategy
from particula.execution.statistical_coupling import StatisticalCoupling
from particula.particles import ParticleData, StatisticalParticleData
from particula.particles.statistical_exchange import StatisticalExchange
from particula.particles.tests.statistical_particle_data_test import (
    _build_test_aerosol,
)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("scale", [100.0, 1e4 * np.finfo(float).tiny, 1e306])
@pytest.mark.parametrize("wet", [False, True])
def test_snapshot_routes_by_wet_mass(device, scale, wet):
    """Track physical members by dry target across exchange and restart."""
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")

    diameter = np.array([[10, 11], [2, 12]]) * 1e-9
    dry = np.pi / 6 * 1500 * diameter**3
    water = np.zeros_like(dry)
    if wet:
        # The 2 and 10 nm particles now have equal wet mass, greater
        # than that of the 12 nm core. The 11 nm arrival stays dry.
        water[:, 0] = np.pi / 6 * 1500 * (20e-9) ** 3 - dry[:, 0]
    mass = np.stack((dry / 4, 3 * dry / 4, water), axis=2)
    number = np.array([[4, 8], [12, 16]])
    charge = np.array([[-2.0, 3.0], [1.0, -1.0]])
    volume = np.array([0.25, 2.0])
    particles = StatisticalParticleData.from_resolved(
        ParticleData(
            masses=mass,
            population=number * scale,
            charge=charge,
            density=np.array([1500.0, 1500.0, 1000.0]),
            volume=volume,
            distribution_type="particle_resolved",
        ),
        species=("core", "solute"),
        water_index=2,
        capacity=2,
        buffer_capacity=0,
    )
    exchange = StatisticalExchange(((0, 1, 0.25),))
    process = Dilution(DilutionStrategy(0.0))
    with process.prepare(
        _build_test_aerosol(particles),
        device=device,
        time_step=1.0,
        statistical_capacity=4,
        statistical_coupling=StatisticalCoupling(exchange=exchange),
    ) as owner:
        owner.step()
        with process.resume(owner.checkpoint()) as replay:
            for simulation in (owner, replay):
                result = simulation.snapshot().particles
                np.testing.assert_array_equal(result.volume, volume)
                np.testing.assert_allclose(
                    result.population.sum(1) / scale,
                    [9, 31],
                    rtol=1e-14,
                    atol=0,
                )
                donor, box = result.boxes
                packet = box.packet
                # Match by dry diameter, independently of packet order.
                order = np.argsort(packet["target"])
                np.testing.assert_allclose(
                    packet["target"][order] * 1e9,
                    [2, 10, 11, 12],
                    rtol=1e-14,
                    atol=0,
                )
                rows = packet["row"][order]
                np.testing.assert_array_equal(rows, [0, 0 if wet else 1, 1, 1])
                np.testing.assert_array_equal(
                    packet["charge"][order], [1, -2, 3, -1]
                )
                np.testing.assert_array_equal(
                    packet["exchange_origin"][order[1:3]],
                    donor.packet["exchange_origin"],
                )
                np.testing.assert_allclose(
                    packet["count"][order] * box.weight[rows] / scale,
                    [12, 1, 2, 16],
                    rtol=1e-14,
                    atol=0,
                )
                edges = np.argsort(packet["edge_group"])[order]
                np.testing.assert_allclose(
                    packet["node_mass"][edges].sum(1),
                    mass.reshape(4, 3)[[2, 0, 1, 3]],
                    rtol=1e-14,
                    atol=0,
                )


def test_wet_means_with_independent_scales():
    """Weight both endpoints and whole flanks without extensive products."""
    from particula.execution.statistical_endpoints import _mean_wet_mass

    tiny = np.finfo(float).tiny
    # Group 0 has a finite mean despite a vanishing extensive mass.
    # Group 1 spans distinct subgroups whose combined count overflows.
    groups = np.array([0, 1, 0, 1])
    counts = np.array([[tiny, 2 * tiny], [0, 1e308], [5 * tiny, 0], [0, 1e308]])
    wet = np.array([[1e-22, 4e-22], [0, 2.0], [7e-22, 0], [0, 6.0]])
    with np.errstate(all="raise"):
        means = _mean_wet_mass(groups, wet[:, :, None], counts)
    np.testing.assert_allclose(means, [5.5e-22, 4.0], rtol=1e-15, atol=0)


def test_snapshot_places_whole_origins_in_encounter_order():
    """Allocate a buffer, fill the last core, then route a split origin."""
    from particula.execution.statistical_endpoints import _restore_box
    from particula.particles.tests.statistical_condensation_shape_test import (
        _one_flank,
    )

    particles = _one_flank()  # One retained row, one free core and one buffer.
    scale = 1e4 * np.finfo(float).tiny
    mass = np.zeros((1, 10, 2))
    mass[0, 1::2, 0] = np.array([1, 4, 9, 15, 1]) * 1e-22
    counts = np.zeros((1, 10))
    counts[0, 1::2] = scale * np.array([1, 2, 3, 1, 9])
    nodes = ParticleData(
        masses=mass,
        population=counts,
        charge=np.zeros_like(counts),
        density=np.array([1500.0, 1000.0]),
        volume=particles.volume,
        distribution_type="particle_resolved",
    )
    # Row, subgroup, draws, resolution, exchange origin.
    labels = np.array(
        [
            [0, 0, 1, 1, 5],
            [-3, 0, 1, 1, 90],
            [-3, 0, 1, 1, 70],
            [-3, 0, 1, 1, 7],
            [-3, 0, 1, 1, 7],
        ],
        dtype=np.int64,
    )
    _restore_box(particles, 0, nodes, labels)
    particles.validate_representation()
    box = particles.boxes[0]
    packet = box.packet
    # Origin 7 has mean (15 + 9 * 1) / 10 = 2.4, below the geometric
    # midpoint of 1 and 9. Both flanks must join the retained core.
    rows = dict(zip(packet["exchange_origin"], packet["row"], strict=True))
    assert rows == {5: 0, 90: 1, 70: 2, 7: 0}
    np.testing.assert_array_equal(box.role, [0, 3, 0])
    origin = packet["exchange_origin"][packet["edge_group"]]
    np.testing.assert_allclose(
        packet["node_count"][origin == 7].sum(1) * box.weight[0] / scale,
        [1, 9],
        rtol=1e-14,
        atol=0,
    )
