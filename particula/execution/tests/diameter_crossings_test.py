"""Applied growth and merger crossings on the prepared Warp CPU runner."""

from dataclasses import replace

import numpy as np
import pytest

from particula.dynamics import (
    BrownianCoagulationStrategy,
    Coagulation,
    WallLoss,
)
from particula.dynamics.wall_loss.wall_loss_strategies import (
    SphericalWallLossStrategy,
)
from particula.execution.crossings import DiameterCrossings
from particula.execution.tests.prepared_cohort_test import cohort_case
from particula.execution.tests.prepared_test import condensation_case

wp = pytest.importorskip("warp")
CUT = 5e-9


def growth_case():
    """One 4 nm dry particle and one free slot in 1 m³ of supersaturated air."""
    initial, growth = condensation_case()
    particles = initial.particles
    particles.volume[:] = 1
    particles.masses[:] = 0
    particles.masses[0, 0, 1] = particles.density[1] * np.pi / 6 * (4e-9) ** 3
    particles.population[:] = [[1, 0]]
    particles.charge[:] = 0
    initial.gas.concentration[:, 2] = 1
    return initial, growth


def physical_bytes(sim):
    """Canonical physical and RNG payloads, excluding the observer ledger."""
    saved = sim.checkpoint().resident
    return saved.payloads, saved.rng_continuation


@pytest.mark.parametrize("remove", [False, True])
def test_growth_before_observation_and_restart(remove, tmp_path):
    """A crossing persists through loss and exact checkpoint continuation."""
    from particula.execution.checkpoint_io import (
        load_checkpoint,
        save_checkpoint,
    )

    initial, physical = growth_case()
    if remove:
        physical = physical | WallLoss(
            SphericalWallLossStrategy(1e-3, 1e-9, "particle_resolved")
        )
    observed = DiameterCrossings(CUT) | physical
    settings = dict(device="cpu", time_step=1.0, root_seed=17)
    with (
        physical.prepare(initial, **settings) as plain,
        observed.prepare(initial, **settings) as sim,
    ):
        start = sim.crossing_observation()
        np.testing.assert_array_equal(start.counts, [[0, 0]])
        for _ in range(2):
            plain.step()
            sim.step()
            assert physical_bytes(plain) == physical_bytes(sim)
            if sim.completed_steps == 1:
                split = sim.checkpoint()
                midway = sim.crossing_observation()
        end = sim.crossing_observation()
        np.testing.assert_array_equal(
            midway.interval_since(start).counts, [[1, 0]]
        )
        np.testing.assert_array_equal(
            midway.interval_since(start).rates, [[1, 0]]
        )
        np.testing.assert_array_equal(
            end.interval_since(midway).counts, [[0, 0]]
        )
        assert np.count_nonzero(sim.snapshot().particles.population) == int(
            not remove
        )
        final = physical_bytes(sim)
    path = tmp_path / "crossing-checkpoint.npz"
    save_checkpoint(split, path)
    with observed.resume(load_checkpoint(path)) as resumed:
        resumed.step()
        restored = resumed.crossing_observation()
        np.testing.assert_array_equal(
            restored.interval_since(start).counts, [[1, 0]]
        )
        np.testing.assert_array_equal(
            restored.interval_since(start).rates, [[0.5, 0]]
        )
        assert physical_bytes(resumed) == final


@pytest.mark.parametrize("first, expected", [(4e-9, 1), (6e-9, 0)])
def test_applied_merge(first, expected):
    """Only a product with two strictly smaller parents increments merger."""
    initial = cohort_case(seed_diameter=4e-9)
    initial.particles.masses[0, 0, 0] = 1000 * np.pi / 6 * first**3
    strategy = BrownianCoagulationStrategy("particle_resolved")
    kernel = strategy.kernel(initial.particles, 298.15, 101325.0)[0, 1]
    # One almost-certain Brownian collision in one second in a small box.
    initial.particles.volume[:] = kernel / (1 - 1e-8)
    collision = Coagulation(strategy)
    settings = dict(device="cpu", time_step=1, root_seed=17)
    observed = collision | DiameterCrossings(CUT)
    with (
        collision.prepare(initial, **settings) as plain,
        observed.prepare(initial, **settings) as sim,
    ):
        start = sim.crossing_observation()
        for _ in range(2):
            plain.step()
            sim.step()
            assert physical_bytes(plain) == physical_bytes(sim)
            np.testing.assert_array_equal(
                sim.crossing_observation().counts, [[0, expected]]
            )
        assert np.count_nonzero(sim.snapshot().particles.population) == 1
        with observed.resume(sim.checkpoint()) as resumed:
            np.testing.assert_array_equal(
                resumed.crossing_observation().interval_since(start).counts,
                [[0, expected]],
            )


def test_evaporation_faults_before_readout():
    """A decreasing material volume invalidates the observer at a substep."""
    initial, growth = growth_case()
    initial.particles.masses[0, 0, 0] = initial.particles.masses[0, 0, 1]
    initial.gas.concentration[:, 2] = 0
    with (growth | DiameterCrossings()).prepare(
        initial, device="cpu", time_step=1
    ) as sim:
        sim.step()
        with pytest.raises(ValueError, match="monotonically"):
            sim.crossing_observation()


def test_interval_exposure_identity_and_detachment():
    """Normalize per box and across unequal box volumes on the same run."""
    from particula import Aerosol
    from particula.gas import EnvironmentData, GasData
    from particula.particles import ParticleData

    initial, growth = growth_case()
    p, gas, env = initial.particles, initial.gas, initial.environment

    def duplicate(array):
        return np.repeat(array, 2, axis=0)

    initial = Aerosol(
        particles=ParticleData(
            masses=duplicate(p.masses),
            population=duplicate(p.population),
            density=p.density,
            charge=duplicate(p.charge),
            volume=np.array([0.25, 2.0]),
            distribution_type="particle_resolved",
        ),
        gas=GasData(
            gas.name,
            gas.molar_mass,
            duplicate(gas.concentration),
            gas.partitioning,
        ),
        environment=EnvironmentData(
            duplicate(env.temperature),
            duplicate(env.pressure),
            duplicate(env.saturation_ratio),
        ),
    )
    initial.gas.concentration[1, 2] = 0  # Inactive water lane, dry seed.
    processes = growth | DiameterCrossings()
    settings = dict(
        device="cpu", time_step=2, logical_box_ids=("small", "large")
    )
    with (
        processes.prepare(initial, **settings) as sim,
        processes.prepare(initial, **settings) as independent,
    ):
        start = sim.crossing_observation()
        with pytest.raises(ValueError, match="elapsed"):
            start.interval_since(start)
        sim.step()
        end = sim.crossing_observation()
        interval = end.interval_since(start)
        np.testing.assert_array_equal(interval.counts, [[1, 0], [0, 0]])
        np.testing.assert_array_equal(interval.rates, [[2, 0], [0, 0]])
        np.testing.assert_allclose(interval.pooled_rates, [1 / 4.5, 0])
        with pytest.raises(ValueError, match="different runs"):
            end.interval_since(independent.crossing_observation())
        with pytest.raises(ValueError, match="boxes"):
            end.interval_since(replace(start, box_ids=start.box_ids[::-1]))
        with pytest.raises(ValueError, match="fixed box volumes"):
            end.interval_since(replace(start, volumes=start.volumes[::-1]))
        end.counts[:] = 70
        end.volumes[:] = 33
        actual = sim.crossing_observation()
        np.testing.assert_array_equal(actual.counts, [[1, 0], [0, 0]])
        np.testing.assert_array_equal(actual.volumes, [0.25, 2.0])


def test_exact_material_volume_boundary_and_applied_pairs():
    """Exercise the production observers around equality and writer rejection."""
    from particula.gpu.kernels.coagulation import (
        _compact_applied_collision_pairs_kernel,
        apply_coagulation_kernel,
    )
    from particula.gpu.kernels.crossings import (
        observe_growth,
        observe_mergers,
        save_volumes,
    )

    def array(values, dtype=wp.float64):
        return wp.array(np.asarray(values), dtype=dtype, device="cpu")

    cut = np.pi / 6 * CUT**3
    smaller = np.nextafter(cut, 0)
    larger = np.nextafter(cut, np.inf)
    four = np.pi / 6 * (4e-9) ** 3
    previous = array(
        [[four, smaller, cut, larger, four, four, four, four, four]]
    )
    # One exactly 4->5 nm update, one reaching only the preceding float,
    # two particles already at/above the cut, and two disjoint future pairs.
    masses = array(
        [
            [
                [v]
                for v in (
                    cut,
                    smaller,
                    larger,
                    larger,
                    four,
                    four,
                    four,
                    four,
                    four,
                )
            ]
        ]
    )
    density = array([1.0])
    counts = array([[0, 0]], wp.int64)
    failure = array([0], wp.int32)
    common = [masses, density, previous, wp.float64(cut), counts, failure]
    wp.launch(observe_growth, previous.shape, common, device="cpu")
    np.testing.assert_array_equal(counts.numpy(), [[1, 0]])
    assert failure.numpy()[0] == 0
    wp.launch(
        save_volumes, previous.shape, [masses, density, previous], device="cpu"
    )
    pairs = array([[[4, 5], [8, 8], [6, 7]]], wp.int32)
    applied = array([3], wp.int32)
    population = array(np.ones(previous.shape))
    charge = array(np.zeros(previous.shape))
    wp.launch(
        apply_coagulation_kernel,
        (1, 3),
        [masses, population, charge, pairs, applied],
        device="cpu",
    )
    wp.launch(
        _compact_applied_collision_pairs_kernel,
        1,
        [pairs, applied],
        device="cpu",
    )
    wp.launch(observe_mergers, (1, 3), [*common, pairs, applied], device="cpu")
    np.testing.assert_array_equal(applied.numpy(), [2])
    np.testing.assert_array_equal(population.numpy()[0, [5, 7, 8]], [0, 0, 1])
    np.testing.assert_array_equal(counts.numpy(), [[1, 2]])


@pytest.mark.parametrize(
    "threshold", [0, -1, True, np.nan, np.inf, 1e200, 1e-200]
)
def test_invalid_threshold(threshold):
    """Reject invalid diameters and unrepresentable spherical volumes."""
    initial, growth = growth_case()
    with pytest.raises(ValueError, match="target diameter"):
        (growth | DiameterCrossings(threshold)).prepare(
            initial, device="cpu", time_step=1
        )


def test_reject_unsupported_populations_and_processes():
    """Reject weighted particles, dilution and adaptive merger passes."""
    from particula.dynamics import Dilution, DilutionStrategy
    from particula.gpu.kernels.coagulation import CoagulationSubcyclingConfig

    initial, growth = growth_case()
    observer = DiameterCrossings()
    initial.particles.population[0, 0] = 2
    with pytest.raises(ValueError, match="unit active"):
        (growth | observer).prepare(initial, device="cpu", time_step=1)
    initial.particles.population[0, 0] = 1
    with pytest.raises(ValueError, match="unsupported process"):
        (Dilution(DilutionStrategy(0.1)) | observer).prepare(
            initial, device="cpu", time_step=1
        )
    with pytest.raises(ValueError, match="fixed-step Brownian"):
        (
            Coagulation(BrownianCoagulationStrategy("particle_resolved"))
            | observer
        ).prepare(
            initial,
            device="cpu",
            time_step=1,
            coagulation_subcycling=CoagulationSubcyclingConfig(
                0.1, 10, 10000000
            ),
        )


def test_corrupt_ledger_and_changed_threshold_rejected():
    """Resume validates ledger values and the frozen comparison threshold."""
    initial, growth = growth_case()
    with (growth | DiameterCrossings()).prepare(
        initial, device="cpu", time_step=1
    ) as sim:
        sim.step()
        saved = sim.checkpoint()
    with pytest.raises(ValueError, match="configuration/order"):
        (growth | DiameterCrossings(6e-9)).resume(saved)
    damaged = tuple(
        replace(item, data=np.array([[-1, 0]], dtype="<i8").tobytes())
        if item.role == "crossing_counts"
        else item
        for item in saved.auxiliary
    )
    with pytest.raises(ValueError, match="nonnegative"):
        (growth | DiameterCrossings()).resume(replace(saved, auxiliary=damaged))
