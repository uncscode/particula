"""End-to-end budgets and exact replay for fixed statistical event layouts."""

from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from particula.dynamics import (
    BrownianCoagulationStrategy,
    Coagulation,
    Dilution,
    DilutionStrategy,
)
from particula.execution.checkpoint_io import load_checkpoint, save_checkpoint
from particula.execution.statistical_coupling import (
    StatisticalCoupling,
    StatisticalIonConfig,
)
from particula.execution.tests.statistical_coupling_test import (
    _build_test_aerosol,
    _check_transport,
    _inventory,
    _network,
    _parcel,
    _saturation_case,
)


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    """Target a real accelerator when the runtime exposes one."""
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return request.param


def _capture(owner):
    """Record without consuming a physical interval or a random draw."""
    if owner.device.native.startswith("cuda"):
        owner.capture()
        assert owner.captured


def test_coupled_exchange(device, tmp_path):
    """Mix independently diluted charged particles and free ion pools."""
    particles, ions, exchange, matrix = _network()
    state = _build_test_aerosol(particles)
    loss = Dilution(DilutionStrategy(0.1))
    with loss.prepare(
        state,
        device=device,
        time_step=1.0,
        statistical_coupling=StatisticalCoupling(ions, exchange=exchange),
        statistical_capacity=4,
    ) as owner:
        _capture(owner)
        owner.step()
        _check_transport(
            particles, owner.snapshot().particles, matrix * np.exp(-0.1)
        )
        path = tmp_path / "mix.npz"
        save_checkpoint(owner.checkpoint(), path)
        with loss.resume(load_checkpoint(path)) as replay:
            _capture(replay)
            replay.run(3)
            owner.run(3)
            expected = np.linalg.matrix_power(matrix, 4) * np.exp(-0.4)
            _check_transport(particles, replay.snapshot().particles, expected)
            np.testing.assert_allclose(
                replay.ion_inventory.counts, expected @ ions.counts, rtol=2e-14
            )
            for left, right in zip(
                owner.checkpoint().side, replay.checkpoint().side, strict=True
            ):
                np.testing.assert_array_equal(left, right)


def test_growth_collision(device):
    """Preserve mapped dry and liquid mass while sharing both operators."""
    from particula.dynamics.condensation.tests.statistical_condensation_test import (
        _make_case,
        _wet_inventory,
    )

    growth, state, _ = _make_case(pairs=((2, 0),))
    events = Coagulation(BrownianCoagulationStrategy("particle_resolved"))

    def inventory(aerosol):
        return (
            _wet_inventory(aerosol)
            + aerosol.gas.concentration[:, [2, 1]]
            * aerosol.particles.volume[:, None]
        )

    with (growth | events).prepare(
        state, device=device, time_step=1e-5
    ) as owner:
        _capture(owner)
        owner.step()
        result = owner.snapshot()
        np.testing.assert_allclose(
            inventory(result), inventory(state), rtol=3e-13, atol=0
        )
        assert result.particles.boxes[0].clock == 1e-5
        assert np.any(result.gas.concentration != state.gas.concentration)


def test_ion_events(device):
    """Capture attachment into a formerly idle point with its own counter."""
    state = _parcel()
    ions = _inventory(state, [1, 0, 0])
    with Dilution(DilutionStrategy(0.0)).prepare(
        state,
        device=device,
        time_step=10000,
        statistical_coupling=StatisticalCoupling(ions, StatisticalIonConfig()),
    ) as owner:
        _capture(owner)
        with pytest.raises(ValueError, match="LF2013"):
            owner.update_environment(temperature=300)
        owner.step()
        assert owner.ion_inventory.counts[0, 0] == 0
        np.testing.assert_allclose(
            owner.snapshot().particles.charge_inventory, [1]
        )


@pytest.mark.parametrize("batch_size", [1, 4])
def test_buffered_daughters(device, tmp_path, batch_size):
    """Match the independent full-pair race and restart with a live buffer."""
    from particula.execution.tests.prepared_statistical_coagulation_test import (
        _make_case,
    )

    collision, state = _make_case()
    collision.statistical_max_batch_size = batch_size
    pipeline = collision | Dilution(DilutionStrategy(0.0))
    controls = dict(device=device, time=20.0, time_step=0.5, root_seed=83)
    with collision.prepare(state, **controls) as standalone:
        standalone.step()
        expected = standalone.snapshot().particles
    with pipeline.prepare(state, statistical_capacity=48, **controls) as owner:
        _capture(owner)
        owner.step()
        first = owner.snapshot().particles
        assert 0 < first.population[0].sum() < 36
        assert np.any(first.boxes[0].role == 1)
        np.testing.assert_allclose(
            first.species_mass_inventory,
            state.particles.species_mass_inventory,
            rtol=2e-13,
            atol=0,
        )
        np.testing.assert_array_equal(
            first.population.sum(1), expected.population.sum(1)
        )
        np.testing.assert_array_equal(first.boxes[0].rng, expected.boxes[0].rng)
        path = tmp_path / "live.npz"
        save_checkpoint(owner.checkpoint(), path)
        with pipeline.resume(load_checkpoint(path)) as replay:
            _capture(replay)
            for run in (owner, replay):
                run.update_environment(temperature=295.0)
                run.step()
            np.testing.assert_array_equal(
                owner.snapshot().particles.population,
                replay.snapshot().particles.population,
            )
            assert replay.current_time == 21.0
            for left, right in zip(
                owner.checkpoint().side, replay.checkpoint().side, strict=True
            ):
                np.testing.assert_array_equal(left, right)


def test_activated_source(device, tmp_path):
    """Start empty and recapture with newborns visible to downstream loss."""
    from particula.dynamics.tests.native_nucleation_test import (
        fixture,
        runnable,
    )
    from particula.execution.tests.prepared_restart_capture_test import scenario
    from particula.particles import StatisticalParticleData

    state, config = fixture(capacity=8)
    source = runnable(state, config, prescribed_saturation=True)
    resolved = state.particles
    resolved.population[:] = 0
    resolved.masses[:] = 0
    state.particles = StatisticalParticleData.from_resolved(
        resolved, species=("A", "B", "inert"), capacity=8, buffer_capacity=4
    )
    _, wall, _ = scenario("coupled_spherical")
    pipeline = (
        source
        | Coagulation(BrownianCoagulationStrategy("particle_resolved"))
        | wall
        | Dilution(DilutionStrategy(0.1))
    )
    with pipeline.prepare(state, device=device, time_step=1e-4) as owner:
        _capture(owner)
        with pytest.raises(ValueError, match="validity domain"):
            owner.update_environment(temperature=500)
        with pytest.raises(ValueError, match="validity domain"):
            owner.update_gas(np.ones(4) * 1e8)
        np.testing.assert_array_equal(
            owner.snapshot().gas.concentration, state.gas.concentration
        )
        owner.step()
        result = owner.snapshot()
        assert result.particles.population.sum() > 0
        assert 2 in result.particles.boxes[0].role
        path = tmp_path / "source.npz"
        save_checkpoint(owner.checkpoint(), path)
        with pipeline.resume(load_checkpoint(path)) as replay:
            _capture(replay)
            owner.step()
            replay.step()
            np.testing.assert_array_equal(
                owner.snapshot().particles.population,
                replay.snapshot().particles.population,
            )
            np.testing.assert_array_equal(
                owner.snapshot().gas.concentration,
                replay.snapshot().gas.concentration,
            )


def test_pipeline_fault_and_restart_guards(device):
    """An overfull receiver faults the owner and leaves the input untouched."""
    particles, ions, exchange, _ = _network()
    original = particles.copy()
    state = _build_test_aerosol(particles)
    loss = Dilution(DilutionStrategy(0.0))
    with loss.prepare(
        state,
        device=device,
        time_step=1.0,
        statistical_coupling=StatisticalCoupling(ions, exchange=exchange),
        statistical_capacity=1,
    ) as owner:
        saved = owner.checkpoint()
        _capture(owner)
        owner.step()
        with pytest.raises(ValueError, match="exchange capacity"):
            owner.snapshot()
        with pytest.raises(RuntimeError, match="fault"):
            owner.step()
    _check_transport(original, particles, np.eye(3))
    with pytest.raises(ValueError, match="configuration"):
        Dilution(DilutionStrategy(0.4)).resume(saved)
    with pytest.raises(ValueError, match="continuation"):
        loss.resume(
            replace(saved, side=(saved.side[0][:, :0], *saved.side[1:]))
        )
    damaged = saved.side[0].copy()
    damaged[0, 0, 0] = -1
    with pytest.raises(ValueError, match="labels"):
        loss.resume(replace(saved, side=(damaged, *saved.side[1:])))
    with pytest.raises(ValueError, match="statistical_capacity"):
        loss.prepare(state, device=device, time_step=1, statistical_capacity=0)


def test_chemistry_with_mixing(device, tmp_path):
    """Test nonlinear production on full fitted ranks before each transfer."""
    from particula.dynamics.chemistry.tests.statistical_test import (
        _get_mixed_bulk,
        _get_particle_growth,
    )
    from particula.particles.statistical_exchange import StatisticalExchange

    state, chemistry = _get_mixed_bulk()
    state.gas.partitioning[0] = True
    growth = _get_particle_growth(state)
    ids = state.particles.box_ids
    exchange = StatisticalExchange(((ids[0], ids[1], 2e7),))
    pipeline = growth | chemistry | Dilution(DilutionStrategy(0.1))
    with pipeline.prepare(
        state,
        device=device,
        time_step=1e-8,
        statistical_coupling=StatisticalCoupling(exchange=exchange),
        statistical_capacity=1024,
    ) as owner:
        _capture(owner)
        owner.step()
        first = owner.snapshot()
        chemistry.execute(state, 1e-8)
        expected = (
            exchange.matrix(ids, 1e-8)
            @ state.particles.species_mass_inventory[:, 1]
            * np.exp(-1e-9)
        )
        np.testing.assert_allclose(
            first.particles.species_mass_inventory[:, 1],
            expected,
            rtol=1e-6,
            atol=0,
        )
        path = tmp_path / "chemistry.npz"
        save_checkpoint(owner.checkpoint(), path)
        with pipeline.resume(load_checkpoint(path)) as replay:
            _capture(replay)
            owner.step()
            replay.step()
            np.testing.assert_array_equal(
                owner.snapshot().particles.species_mass_inventory,
                replay.snapshot().particles.species_mass_inventory,
            )


def test_ordered_cycle(device, tmp_path):
    """Newborn particles grow before sinking and simultaneous exchange."""
    from particula.dynamics import Nucleation, NucleationSourceConfig
    from particula.dynamics.condensation.tests.statistical_condensation_test import (
        _make_case,
    )
    from particula.dynamics.nucleation.nucleation_strategies import (
        InjectionComposition,
    )
    from particula.dynamics.nucleation.species_mapping import (
        NucleationSpeciesMap,
    )
    from particula.dynamics.tests.native_nucleation_test import (
        fixture,
        runnable,
    )
    from particula.execution.tests.prepared_restart_capture_test import scenario
    from particula.particles import StatisticalParticleData
    from particula.particles.statistical_exchange import StatisticalExchange

    growth, state, resolved = _make_case(pairs=((2, 0),))
    sample, config = fixture()
    source = runnable(sample, config)
    strategy = replace(
        source.source_config.strategy,
        coefficient=1e-6,
        validity_domain=replace(
            source.source_config.strategy.validity_domain, saturation=None
        ),
        injection_composition=InjectionComposition((0, 0, 30000)),
    )
    commit = replace(
        source.commit_config,
        requested_scale=np.ones(2),
        minimum_scale=np.full(2, 0.1),
        minimum_volume=np.full(2, 0.001),
    )
    source = Nucleation(
        NucleationSourceConfig(
            strategy, 2, NucleationSpeciesMap(tuple(state.gas.name), ((2, 0),))
        ),
        commit,
    )
    particles = resolved.particles
    particles.volume = np.array([1e-12, 2e-12])
    particles.population = np.array(
        [[12, 20, 10, 8, 6], [6, 10, 5, 4, 3]], dtype=float
    )
    particles.masses = np.concatenate((particles.masses, particles.masses * 2))
    particles.charge = np.zeros_like(particles.population)
    state.gas.concentration = np.concatenate(
        (state.gas.concentration, state.gas.concentration * 0.6)
    )
    state.environment.temperature = np.array([298.0, 296.0])
    state.environment.pressure = np.full(2, 101325.0)
    state.environment.saturation_ratio = np.ones((2, 3))
    state.particles = StatisticalParticleData.from_resolved(
        particles,
        species=("organic",),
        water_index=1,
        capacity=8,
        buffer_capacity=8,
    )
    _, wall, _ = scenario("coupled_spherical")
    collision = Coagulation(BrownianCoagulationStrategy("particle_resolved"))
    sequence = (
        source | growth | collision | wall | Dilution(DilutionStrategy(0.1))
    )
    ids = state.particles.box_ids
    exchange = StatisticalExchange(
        ((ids[0], ids[1], 500.0), (ids[1], ids[0], 1000.0))
    )
    settings = dict(time_step=1e-4, device=device, statistical_capacity=128)
    with sequence.prepare(state, **settings) as isolated:
        isolated.step()
        before = isolated.snapshot()
    with sequence.prepare(
        state,
        statistical_coupling=StatisticalCoupling(exchange=exchange),
        **settings,
    ) as owner:
        _capture(owner)
        owner.step()
        first = owner.snapshot()
        _check_transport(
            before.particles, first.particles, exchange.matrix(ids, 1e-4)
        )
        assert first.particles.charge_inventory.sum() > 0
        np.testing.assert_array_equal(
            first.gas.concentration, before.gas.concentration
        )
        path = tmp_path / "cycle.npz"
        save_checkpoint(owner.checkpoint(), path)
        with sequence.resume(load_checkpoint(path)) as replay:
            _capture(replay)
            for job in (owner, replay):
                job.update_gas(state.gas.concentration * 0.8)
                job.update_environment(temperature=[297.0, 302.0])
                job.step()
            np.testing.assert_array_equal(
                owner.snapshot().particles.species_mass_inventory,
                replay.snapshot().particles.species_mass_inventory,
            )
            np.testing.assert_array_equal(
                owner.snapshot().gas.concentration,
                replay.snapshot().gas.concentration,
            )


def test_statistical_grid_replay_on_independent_streams():
    """Reorder boxes and queue simultaneous closed-grid cycles on CUDA."""
    from contextlib import ExitStack

    from particula.execution.communication import (
        CommunicationConfiguration,
        CommunicationMap,
        CommunicationMapForm,
        CommunicationTransportMode,
        PrescribedVolumeUpdate,
    )
    from particula.execution.resident_communication import (
        get_statistical_exchange,
    )

    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    device = "cuda:0"
    particles, ions, _, matrix = _network()
    loss = Dilution(DilutionStrategy(0.03))
    jobs = []
    with ExitStack() as stack:
        for order in ([0, 1, 2], [1, 2, 0]):
            local = particles.copy()
            local.boxes = tuple(particles.boxes[i] for i in order)
            local.box_ids = tuple(particles.box_ids[i] for i in order)
            local.volume = particles.volume[order]
            streams = replace(
                ions, box_ids=local.box_ids, counts=ions.counts[order]
            )
            graph = CommunicationMap(
                CommunicationMapForm.ARBITRARY_PAIRS,
                CommunicationTransportMode.PARTICLES,
                3,
                wp.array(np.argsort(order), dtype=wp.int32, device=device),
                wp.array(
                    np.argsort(order)[[1, 2, 0]], dtype=wp.int32, device=device
                ),
                wp.array([1, 1, 1], dtype=wp.int32, device=device),
                wp.array([0.5, 0.75, 0.125], dtype=wp.float64, device=device),
            )
            config = CommunicationConfiguration(
                graph, PrescribedVolumeUpdate(None), ()
            )
            exchange = get_statistical_exchange(local, config, device=device)
            graph.rates.zero_()
            job = stack.enter_context(
                loss.prepare(
                    _build_test_aerosol(local),
                    device=device,
                    time_step=1,
                    statistical_capacity=4,
                    statistical_coupling=StatisticalCoupling(
                        streams, exchange=exchange
                    ),
                )
            )
            _capture(job)
            jobs.append((job, order))
        assert jobs[0][0]._stream != jobs[1][0]._stream
        for job, _ in jobs:
            job.run(3)
        expected = np.linalg.matrix_power(matrix, 3) * np.exp(-0.09)
        for job, order in jobs:
            snapshot = job.snapshot().particles
            np.testing.assert_allclose(
                snapshot.species_mass_inventory,
                (expected @ particles.species_mass_inventory)[order],
                rtol=1e-13,
                atol=0,
            )
            np.testing.assert_allclose(
                job.ion_inventory.counts,
                (expected @ ions.counts)[order],
                rtol=1e-13,
                atol=0,
            )
            assert all(box.clock == 3 for box in snapshot.boxes)


def test_collision_budget_fault(device):
    """Event work bounds fault a prepared cycle before observation."""
    from particula.execution.tests.prepared_statistical_coagulation_test import (
        _make_case,
    )

    process, state = _make_case(max_events=1)
    with process.prepare(
        state,
        device=device,
        time_step=0.5,
        root_seed=83,
        statistical_capacity=48,
    ) as owner:
        _capture(owner)
        owner.step()
        with pytest.raises(ValueError, match="statistical event"):
            owner.checkpoint()
        with pytest.raises(RuntimeError, match="fault"):
            owner.snapshot()


def test_exchange_all_material(device):
    """A depleted donor can accept material again on subsequent cycles."""
    from particula.particles.statistical_exchange import StatisticalExchange

    particles, ions, _, _ = _network()
    exchange = StatisticalExchange(((51, 12, 1.0), (12, 51, 1.0), (7, 12, 1.0)))
    loss = Dilution(DilutionStrategy(0.0))
    matrix = exchange.matrix(particles.box_ids, 1)
    with loss.prepare(
        _build_test_aerosol(particles),
        device=device,
        time_step=1.0,
        statistical_coupling=StatisticalCoupling(ions, exchange=exchange),
        statistical_capacity=4,
    ) as owner:
        _capture(owner)
        owner.step()
        _check_transport(particles, owner.snapshot().particles, matrix)
        owner.step()
        _check_transport(particles, owner.snapshot().particles, matrix @ matrix)


def test_full_distributions_after_exchange(device):
    """Compare all number and species CDF ordinates to a native transfer."""
    from particula.dynamics.chemistry.tests.statistical_test import (
        _get_mixed_bulk,
    )
    from particula.particles.statistical_exchange import StatisticalExchange

    state, chemistry = _get_mixed_bulk()
    chemistry.execute(state, 1e-8)
    particles = state.particles
    particles.boxes[1].weight *= 2.0
    first, second = particles.box_ids
    exchange = StatisticalExchange(
        ((first, second, 0.25), (second, first, 0.125))
    )
    expected = particles.copy()
    with Dilution(DilutionStrategy(0.0)).prepare(
        state,
        device=device,
        time_step=1.0,
        statistical_capacity=1024,
        statistical_coupling=StatisticalCoupling(exchange=exchange),
    ) as owner:
        _capture(owner)
        for _ in range(3):
            owner.step()
            exchange.apply(expected, 1.0)
        actual = owner.snapshot().particles
    diameter = np.geomspace(30e-9, 1e-6, 101)
    fraction = np.r_[0.0, np.geomspace(1e-9, 1.0, 151)]
    for box in range(2):
        oracle = expected.get_distributions(box, diameter, fraction)
        result = actual.get_distributions(box, diameter, fraction)
        for key, values in oracle.items():
            np.testing.assert_allclose(
                result[key], values, rtol=3e-12, atol=0, err_msg=key
            )


def test_ion_cleanup_and_restart(device, tmp_path):
    """Carry attached material and free pools independently through restart."""
    from particula.dynamics.ions.coagulation import POSITIVE_ION_MASS

    state = _parcel()
    ions = _inventory(state, [1, 0, 3])
    sink = Dilution(DilutionStrategy(0.0))
    config = StatisticalCoupling(ions, StatisticalIonConfig(cleanup=True))
    with sink.prepare(
        state, device=device, time_step=10000, statistical_coupling=config
    ) as owner:
        _capture(owner)
        owner.step()
        path = tmp_path / "ions.npz"
        save_checkpoint(owner.checkpoint(), path)
    with sink.resume(load_checkpoint(path)) as replay:
        _capture(replay)
        replay.step()
        np.testing.assert_array_equal(replay.ion_inventory.counts, [[0, 0, 0]])
        particles = replay.snapshot().particles
        np.testing.assert_allclose(
            particles.species_mass_inventory[0, 1],
            POSITIVE_ION_MASS,
            rtol=1e-14,
            atol=0,
        )
        np.testing.assert_array_equal(particles.charge_inventory, [1])
        assert particles.boxes[0].clock == 20000


def test_stochastic_sink_replay(device):
    """Resume a partially lost packet without repeating the first tickets."""
    state = _parcel(count=200)
    sink = Dilution(DilutionStrategy(0.5), statistical_survival="binomial")
    with sink.prepare(
        state, device=device, time_step=1.0, statistical_capacity=2
    ) as owner:
        _capture(owner)
        owner.step()
        first = owner.snapshot().particles
        assert 0 < first.population.sum() < 200
        assert first.population.sum().is_integer()
        with sink.resume(owner.checkpoint()) as replay:
            _capture(replay)
            replay.step()
            owner.step()
            final = replay.snapshot().particles
            np.testing.assert_array_equal(
                final.population, owner.snapshot().particles.population
            )
            assert final.boxes[0].rng[1] == 200 + first.population.sum()


def test_idle_and_full_carrier(device, monkeypatch):
    """Preserve initial packets and reuse the same arrays on every replay."""
    from particula.execution.tests.prepared_statistical_coagulation_test import (
        _make_case,
    )
    from particula.particles.statistical_archive import _pack_statistical_state

    collision, state = _make_case()
    sequence = collision | Dilution(DilutionStrategy(0.0))
    controls = dict(
        device=device, time_step=0.5, root_seed=83, statistical_capacity=48
    )

    def check_packet(expected, actual):
        """Include unoccupied boxes, labels, controller state and random words."""
        original, arrays = _pack_statistical_state(expected)
        restored, other = _pack_statistical_state(actual)
        assert original == restored
        assert arrays.keys() == other.keys()
        for key, values in arrays.items():
            np.testing.assert_array_equal(values, other[key])

    def reject(*args, **kwargs):
        """Reject a device allocation or payload download inside a step."""
        raise AssertionError("unexpected allocation or host observation")

    with sequence.prepare(state, **controls) as owner:
        check_packet(state.particles, owner.snapshot().particles)
        _capture(owner)
        with monkeypatch.context() as guard:
            guard.setattr(wp.array, "numpy", reject)
            for name in ("zeros", "empty", "clone", "empty_like", "zeros_like"):
                guard.setattr(wp, name, reject)
            owner.step()
        full = owner.snapshot()
    assert (
        np.count_nonzero(full.particles.boxes[0].role)
        == full.particles.buffer_capacity
    )
    assert not full.particles.boxes[1].weight.size
    with sequence.prepare(full, **controls) as owner:
        check_packet(full.particles, owner.snapshot().particles)
        with sequence.resume(owner.checkpoint()) as replay:
            check_packet(full.particles, replay.snapshot().particles)


def _split_population(members=2.0, intervals=4):
    """Create two identical, independent finite groups with refined flanks."""
    from particula.particles import StatisticalParticleData
    from particula.particles._statistical.condensation_shape import (
        _refine_flanks,
    )
    from particula.particles.statistical_exchange import StatisticalExchange
    from particula.particles.tests.statistical_condensation_shape_test import (
        _one_flank,
    )

    fit = _one_flank()
    box = fit.boxes[0]
    box.weight[:] = members
    box.packet = _refine_flanks(box.packet, intervals)
    particles = StatisticalParticleData(
        (box, fit.copy().boxes[0]), fit.species, np.ones(2), 2, 1, (5, 9)
    )
    return _build_test_aerosol(particles), StatisticalExchange(
        ((5, 9, 1.0), (9, 5, 1.0))
    )


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda:0"])
def test_finite_group_after_exchange(backend):
    """A two-member group still has exactly one pair after each full transfer."""
    from particula.dynamics.coagulation.tests.statistical_coagulation_test import (
        _process,
    )

    state, exchange = _split_population()
    kernel = _process()
    expected = [-1.0, -1.0]
    np.testing.assert_allclose(kernel.rate(state), expected)
    if backend == "numpy":
        exchange.apply(state.particles, 1.0)
        np.testing.assert_allclose(kernel.rate(state), expected)
        return
    if backend.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    loss = Dilution(DilutionStrategy(0.0))
    with loss.prepare(
        state,
        device=backend,
        time_step=1.0,
        statistical_coupling=StatisticalCoupling(exchange=exchange),
    ) as owner:
        _capture(owner)
        owner.step()
        np.testing.assert_allclose(kernel.rate(owner.snapshot()), expected)
        saved = owner.checkpoint()
        damaged = saved.side[0].copy()
        # The donor owns just one group. Its second slot is another flank.
        damaged[0, 0, 1] -= 1
        with pytest.raises(ValueError, match="subgroup"):
            loss.resume(replace(saved, side=(damaged, *saved.side[1:])))
        with loss.resume(saved) as resumed:
            _capture(resumed)
            resumed.step()
            np.testing.assert_allclose(
                kernel.rate(resumed.snapshot()), expected
            )


def test_collision_after_full_exchange(device):
    """An inflated post-transfer hazard would trigger a spurious collision."""
    state, exchange = _split_population()
    # For seed 5 the second waiting ticket in box 9 gives -log(1-u) = 0.247.
    # Weighting off-diagonal events by 1/0.5 and diagonal events by 1/0.25
    # gives integrated hazards of 0.224 for the group and 0.270 for four
    # unrelated flanks. Both first waits exceed the step.
    state.particles.volume[:] = 1.15e-14
    process = Coagulation(BrownianCoagulationStrategy("particle_resolved"))
    with process.prepare(
        state,
        device=device,
        time_step=1.0,
        root_seed=5,
        statistical_coupling=StatisticalCoupling(exchange=exchange),
    ) as owner:
        _capture(owner)
        owner.run(2)
        np.testing.assert_array_equal(owner.checkpoint().side[3], [2, 2])
        np.testing.assert_allclose(
            owner.snapshot().particles.population.sum(1), [2, 2]
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_saturation_dependency_across_split(reverse, monkeypatch):
    """Gas writes stale a gated source even at the next cycle boundary."""
    from particula.execution import statistical_coupling

    state, source, chemistry = _saturation_case()
    sequence = source | chemistry if reverse else chemistry | source
    with pytest.raises(ValueError, match="thermodynamic refresh provider"):
        sequence.prepare(state, device="cpu", time_step=1e-4)

    # Reproduce a checkpoint prepared before the complete-cycle check.
    with monkeypatch.context() as patch:
        patch.setattr(
            statistical_coupling, "_validate_saturation", lambda *args: None
        )
        with sequence.prepare(state, device="cpu", time_step=1e-4) as owner:
            legacy = owner.checkpoint()
    with pytest.raises(ValueError, match="thermodynamic refresh provider"):
        sequence.resume(legacy)


@pytest.mark.parametrize("constraint", ["pair budget", "statistical_capacity"])
def test_preflight_before_refinement(monkeypatch, constraint):
    """Reject oversized collision or growth geometry before subdivision."""
    from particula.dynamics.condensation.tests.statistical_condensation_test import (
        _make_case,
    )
    from particula.execution import statistical_endpoints

    def reject(*args, **kwargs):
        pytest.fail("subdivision ran before the budget check")

    monkeypatch.setattr(statistical_endpoints, "_refine_flanks", reject)
    growth, state, _ = _make_case(pairs=((2, 0),), compressed=True)
    growth.statistical_flank_intervals = 10**9
    events = Coagulation(
        BrownianCoagulationStrategy("particle_resolved"),
        statistical_max_pair_evaluations=1,
    )
    loss = Dilution(DilutionStrategy(0.0))
    sequence = growth | (events if constraint == "pair budget" else loss)
    with pytest.raises(ValueError, match=constraint):
        sequence.prepare(
            state, device="cpu", time_step=1e-4, statistical_capacity=128
        )


@pytest.mark.parametrize("rounded_zero", [False, True])
def test_refined_count_rejected_before_upload(monkeypatch, rounded_zero):
    """Reject physical underflow even if scaling erases a live endpoint."""
    from particula.execution import statistical_endpoints
    from particula.execution.prepared import PreparedSimulation

    # In the injected case all other endpoints must be normal so they
    # cannot hide a missed underflow to zero.
    weight = (32 if rounded_zero else 6) * np.finfo(float).tiny
    state, exchange = _split_population(weight, intervals=1)
    process = Coagulation(
        BrownianCoagulationStrategy("particle_resolved"),
        statistical_flank_intervals=4,
    )
    if rounded_zero:
        # Isolate rounding to zero at the row-weight multiplication.
        refine = statistical_endpoints._refine_flanks

        def tiny_share(packet, intervals, *, row_weights):
            refined = refine(packet, intervals, row_weights=row_weights)
            refined["node_count"][0] *= 2.0**-60
            assert np.all(refined["node_count"][0] > 0)
            assert np.all(refined["node_count"][0] * weight == 0)
            return refined

        monkeypatch.setattr(statistical_endpoints, "_refine_flanks", tiny_share)

    def reject(*args, **kwargs):
        pytest.fail("uploaded unsupported refined endpoint counts")

    monkeypatch.setattr(PreparedSimulation, "_upload", reject)
    message = (
        "statistical endpoint count below MIN_POSITIVE_COUNT"
        if rounded_zero
        else "insufficient count for refined statistical endpoints"
    )
    with pytest.raises(ValueError, match=f"^{message}$"):
        process.prepare(
            state,
            device="cpu",
            time_step=1.0,
            statistical_coupling=StatisticalCoupling(exchange=exchange),
        )


@pytest.mark.parametrize("factor,intervals", [(6, 1), (12, 4), (32, 4)])
def test_refined_step_zero_restart(device, factor, intervals):
    """Retain all physical endpoints and vacancies across a fresh restart."""
    tiny = np.finfo(float).tiny
    state, exchange = _split_population(factor * tiny, intervals=1)
    process = Coagulation(
        BrownianCoagulationStrategy("particle_resolved"),
        statistical_flank_intervals=intervals,
    )
    with process.prepare(
        state,
        device=device,
        time_step=1.0,
        statistical_coupling=StatisticalCoupling(exchange=exchange),
    ) as owner:
        saved = owner.checkpoint()
        counts = owner._session.particles.population.numpy().copy()
        assert np.count_nonzero(counts) == 4 * intervals
        assert np.any(counts == 0)
        if factor == 12:
            assert counts[counts > 0].min() == tiny
        with process.resume(saved) as replay:
            np.testing.assert_array_equal(
                replay._session.particles.population.numpy(), counts
            )
            for simulation in (owner, replay):
                _capture(simulation)
                simulation.step()
                np.testing.assert_array_equal(
                    simulation.snapshot().particles.population.sum(1),
                    [factor * tiny, factor * tiny],
                )


@pytest.mark.parametrize("invalid", ["ion-only", "LF2013"])
def test_live_ion_domain_with_empty_pools(device, invalid):
    """Check particle eligibility before looking at the free pool counts."""
    from particula.dynamics.ions.statistical import StatisticalIonInventory

    state = _parcel(charge=(101 if invalid == "LF2013" else 0,))
    ions = StatisticalIonInventory.from_particles(
        state.particles, 0 if invalid == "ion-only" else 1, 2
    )
    with Dilution(DilutionStrategy(0.0)).prepare(
        state,
        device=device,
        time_step=1.0,
        statistical_coupling=StatisticalCoupling(ions, StatisticalIonConfig()),
    ) as owner:
        _capture(owner)
        owner.step()
        with pytest.raises(ValueError, match=invalid):
            owner.snapshot()


def test_ion_domain_after_collision(device):
    """Two eligible parents can form a daughter outside the LF2013 table."""
    state = _parcel(charge=(60,), count=2.0)
    state.particles.volume[:] = 1e-20
    ions = _inventory(state, [0, 0, 0])
    process = Coagulation(BrownianCoagulationStrategy("particle_resolved"))
    with process.prepare(
        state,
        device=device,
        time_step=1.0,
        statistical_coupling=StatisticalCoupling(ions, StatisticalIonConfig()),
    ) as owner:
        _capture(owner)
        owner.step()
        with pytest.raises(ValueError, match="LF2013"):
            owner.snapshot()


def test_independent_donor_groups(device):
    """Identical donors sharing a receiver row remain distinct subgroups."""
    from particula.dynamics.coagulation.tests.statistical_coagulation_test import (
        _process,
    )
    from particula.particles.statistical_exchange import StatisticalExchange

    state, _ = _split_population(1.0)
    particles = state.particles
    particles.capacity = 1
    particles.buffer_capacity = 0
    particles.boxes += (particles.copy().boxes[0],)
    particles.box_ids = (5, 9, 15)
    particles.volume = np.ones(3)
    state = _build_test_aerosol(particles)
    exchange = StatisticalExchange(((5, 15, 1.0), (9, 15, 1.0)))
    reference = particles.copy()
    exchange.apply(reference, 1.0)
    with Dilution(DilutionStrategy(0.0)).prepare(
        state,
        device=device,
        time_step=1.0,
        statistical_capacity=12,
        statistical_coupling=StatisticalCoupling(exchange=exchange),
    ) as owner:
        _capture(owner)
        owner.step()
        for result in (reference, owner.snapshot().particles):
            packet = result.boxes[2].packet
            np.testing.assert_array_equal(
                np.bincount(packet["edge_group"]), [4, 4, 4]
            )
            np.testing.assert_allclose(
                _process().rate(_build_test_aerosol(result)), [0, 0, -3]
            )


def test_exchange_subgroups_survive_repeated_splits():
    """Rejoining fractions add counts without creating extra collision groups."""
    from particula.particles.statistical_archive import pack, unpack
    from particula.particles.statistical_exchange import StatisticalExchange

    state, _ = _split_population()
    exchange = StatisticalExchange(((5, 9, 0.3), (9, 5, 0.3)))
    dilution = Dilution(DilutionStrategy(0.02))
    for step in range(20):
        dilution.execute(state, 1.0)
        exchange.apply(state.particles, 1.0)
        if step == 4:
            state.particles = unpack(*pack(state.particles))
        for box in state.particles.boxes:
            np.testing.assert_array_equal(
                np.bincount(box.packet["edge_group"]), [4, 4]
            )
        np.testing.assert_allclose(
            state.particles.population.sum(1), 2 * np.exp(-0.02 * (step + 1))
        )


def _point_pair(first_count, second_count, volume):
    """Bind two equal-volume parcels with identical 100 nm core material."""
    from particula.particles import StatisticalParticleData

    particles = _parcel(count=first_count).particles
    return _build_test_aerosol(
        StatisticalParticleData(
            (
                particles.boxes[0],
                _parcel(count=second_count).particles.boxes[0],
            ),
            particles.species,
            np.full(2, volume),
            1,
            0,
            (5, 9),
        )
    )


def _exchange_points(donor, receiver):
    """Build single-row parcels with representable wet inventories."""
    from particula.particles import ParticleData, StatisticalParticleData

    resolved = ParticleData(
        masses=np.array([[[1e-12]], [[3e-12 if receiver else 0.0]]]),
        population=np.array([[donor], [receiver]]),
        charge=np.zeros((2, 1)),
        density=np.array([1500.0]),
        volume=np.array([0.8, 1.6]),
        distribution_type="particle_resolved",
    )
    return StatisticalParticleData.from_resolved(
        resolved, species=("org",), capacity=1, buffer_capacity=0
    )


def _exchange_small_count(device, fraction, receiver=0.0):
    """Isolate exchange of four minimum normal counts into a single row."""
    from particula.particles.statistical_exchange import StatisticalExchange

    particles = _exchange_points(4 * np.finfo(float).tiny, receiver)
    exchange = StatisticalExchange(((0, 1, fraction),))
    return Dilution(DilutionStrategy(0.0)).prepare(
        _build_test_aerosol(particles),
        device=device,
        time_step=1.0,
        statistical_coupling=StatisticalCoupling(exchange=exchange),
    )


@pytest.mark.parametrize(
    "fraction",
    [0.10, 0.90, 0.25 - 2**-54],
    ids=["incoming", "retained", "one-ulp-below"],
)
@pytest.mark.parametrize("boundary", ["synchronize", "checkpoint"])
def test_exchange_subnormal_fault(device, fraction, boundary):
    """Reject a subnormal endpoint before publishing any receiver."""
    with _exchange_small_count(device, fraction) as owner:
        _capture(owner)
        population = owner._session.particles.population
        before = population.numpy().copy()
        owner.step()
        with pytest.raises(
            ValueError, match="exchange capacity or numeric range"
        ):
            getattr(owner, boundary)()
        np.testing.assert_array_equal(population.numpy(), before)
        with pytest.raises(RuntimeError, match="fault"):
            owner.checkpoint()
        with pytest.raises(RuntimeError, match="fault"):
            owner.step()


@pytest.mark.parametrize("fraction", [0.25, 0.50, 0.75, 1.0])
def test_exchange_minimum_count(device, fraction):
    """Keep exact minima on either side and allow a fully emptied donor."""
    from particula.execution.prepared_statistical_pipeline import (
        validate_pipeline,
    )

    tiny = np.finfo(float).tiny
    with _exchange_small_count(device, fraction) as owner:
        _capture(owner)
        owner.step()
        validate_pipeline(owner.checkpoint())
        np.testing.assert_array_equal(
            owner.snapshot().particles.population[:, 0],
            4 * tiny * np.array([1 - fraction, fraction]),
        )
        if fraction == 0.25:
            # The next 0.75*tiny joins the same origin at the receiver.
            owner.step()
            np.testing.assert_array_equal(
                owner.snapshot().particles.population[:, 0],
                tiny * np.array([2.25, 1.75]),
            )


@pytest.mark.parametrize("receiver", [100.0, 2.0**900])
def test_exchange_shared_row_floor(device, receiver):
    """A shared row preserves both the integer and the minimum count."""
    tiny = np.finfo(float).tiny
    with _exchange_small_count(device, 0.25, receiver) as owner:
        _capture(owner)
        owner.step()
        saved = owner.checkpoint()
        with Dilution(DilutionStrategy(0.0)).resume(saved) as replay:
            for simulation in (owner, replay):
                box = simulation.snapshot().particles.boxes[1]
                assert box.weight.size == 1
                counts = box.packet["node_count"]
                np.testing.assert_array_equal(
                    np.sort(counts[counts > 0] * box.weight[0]),
                    [tiny, receiver],
                )


def test_returning_fraction_preserves_home_row(device):
    """Different growth histories keep the returning fraction distinct."""
    from particula.dynamics.condensation.tests.statistical_condensation_test import (
        _make_case,
    )
    from particula.particles.statistical_exchange import StatisticalExchange

    growth, sample, _ = _make_case(pairs=((2, 0),))
    state = _build_test_aerosol(_exchange_points(100.0, 0.0))
    state.particles.box_ids = (9, 2)
    state.environment.saturation_ratio = np.ones((2, 3))
    state.gas = replace(
        sample.gas, concentration=sample.gas.concentration.repeat(2, axis=0)
    )
    state.gas.concentration[:, 2] = [4e-5, 0.0]
    exchange = StatisticalExchange(((9, 2, 1e-309), (2, 9, 0.5)))
    with growth.prepare(
        state,
        device=device,
        time_step=1.0,
        statistical_coupling=StatisticalCoupling(exchange=exchange),
        statistical_capacity=16,
    ) as owner:
        _capture(owner)
        owner.run(2)
        with growth.resume(owner.checkpoint()) as replay:
            for simulation in (owner, replay):
                box = simulation.snapshot().particles.boxes[0]
                assert box.weight.size == 1
                counts = box.packet["node_count"] * box.weight[0]
                np.testing.assert_array_equal(
                    np.sort(counts[counts > 0]), [100.0 * 1e-309 * 0.5, 100.0]
                )


def test_exchange_rejoined_halves(device):
    """Two half-minimum contributions can form a valid endpoint."""
    from particula.particles.statistical_exchange import StatisticalExchange

    tiny = np.finfo(float).tiny
    exchange = StatisticalExchange(((5, 9, 0.5), (9, 5, 0.5)))
    with Dilution(DilutionStrategy(0.0)).prepare(
        _point_pair(2 * tiny, 0.0, 1.0),
        device=device,
        time_step=1.0,
        statistical_coupling=StatisticalCoupling(exchange=exchange),
    ) as owner:
        _capture(owner)
        owner.run(2)
        np.testing.assert_array_equal(
            owner.snapshot().particles.population[:, 0], [tiny, tiny]
        )


@pytest.mark.parametrize("fraction", [0.4, 0.5, 0.6])
def test_exchange_split_flank_floor(device, fraction):
    """The smaller endpoint can fail while both flank totals stay normal."""
    from particula.particles.statistical_exchange import StatisticalExchange

    tiny = np.finfo(float).tiny
    state, _ = _split_population(6 * tiny, intervals=1)
    exchange = StatisticalExchange(((5, 9, fraction),))
    with Dilution(DilutionStrategy(0.0)).prepare(
        state,
        device=device,
        time_step=1.0,
        statistical_coupling=StatisticalCoupling(exchange=exchange),
    ) as owner:
        _capture(owner)
        owner.step()
        if fraction == 0.5:
            np.testing.assert_array_equal(
                owner.snapshot().particles.population.sum(1),
                [3 * tiny, 9 * tiny],
            )
        else:
            with pytest.raises(ValueError, match="exchange capacity"):
                owner.checkpoint()


@pytest.mark.parametrize("depth", [2.3, np.log(2.5), np.log(2.0)])
def test_survival_endpoint_floor(device, depth):
    """Reject subnormal survivors even when the flank total is normal."""
    from particula.particles.tests.statistical_condensation_shape_test import (
        _one_flank,
    )

    tiny = np.finfo(float).tiny
    particles = _one_flank()
    particles.boxes[0].weight[:] = 6 * tiny
    state = _build_test_aerosol(particles)
    state.gas.concentration[:] = 1.0
    with Dilution(DilutionStrategy(depth)).prepare(
        state, device=device, time_step=1.0, statistical_capacity=2
    ) as owner:
        _capture(owner)
        before = _resident_event_state(owner)
        owner.step()
        if depth == np.log(2.0):
            box = owner.snapshot().particles.boxes[0]
            np.testing.assert_array_equal(
                box.packet["node_count"] * box.weight[0], [[tiny, 2 * tiny]]
            )
            return
        with pytest.raises(ValueError, match="statistical event"):
            owner.synchronize()
        for old, new in zip(before, _resident_event_state(owner), strict=True):
            np.testing.assert_array_equal(new, old)
        with pytest.raises(RuntimeError, match="fault"):
            owner.checkpoint()


def _weighted_flank(counts, weight, *, mass_scale=1.0):
    """Rebuild one subgroup with specified relative counts and scale."""
    from particula.particles._statistical.condensation_shape import (
        _get_shape_packet,
    )
    from particula.particles.tests.statistical_condensation_shape_test import (
        _one_flank,
    )

    particles = _one_flank()
    box = particles.boxes[0]
    packet = box.packet
    scales = mass_scale * np.arange(1, len(counts) + 1)
    box.packet = _get_shape_packet(
        packet["registry"],
        packet["rho"],
        packet["row"],
        packet["charge"],
        packet["edge_group"].repeat(len(counts)),
        packet["node_mass"] * scales[:, None, None],
        counts,
        packet["draws"].repeat(len(counts)),
    )
    box.weight[:] = weight
    return particles


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize("depth_offset", [-1, 0, 1])
@pytest.mark.parametrize("larger", [None, 0, 1])
def test_survival_remainder_tie(device, mode, depth_offset, larger):
    """Round each scaled half independently at the normal count boundary."""
    tiny = np.finfo(float).tiny
    counts = np.ones((1, 2))
    if larger is not None:
        counts[0, larger] = np.nextafter(1.0, 2.0)
    tie = float.fromhex("0x1.62e42fefa39f0p-1")
    depth = tie + depth_offset * np.spacing(tie)
    loss = Dilution(DilutionStrategy(depth), algorithm_mode=mode)
    state = _build_test_aerosol(_weighted_flank(counts, 2 * tiny))
    with loss.prepare(
        state,
        device=device,
        time_step=1.0,
        statistical_coupling=StatisticalCoupling(),
    ) as owner:
        _capture(owner)
        population = owner._session.particles.population
        before = population.numpy().copy()
        owner.step()
        if depth_offset > 0:
            with pytest.raises(ValueError, match="statistical event"):
                owner.checkpoint()
            np.testing.assert_array_equal(population.numpy(), before)
            with pytest.raises(ValueError, match="survivor endpoint"):
                loss.execute(state, 1.0)
            return
        with loss.resume(owner.checkpoint()) as replay:
            result = replay.snapshot().particles.boxes[0]
    loss.execute(state, 1.0)
    if depth_offset == 0:
        # The attenuated total is one float64 step below the stored sum.
        assert before.sum() * np.exp(-depth) == np.nextafter(2 * tiny, 0.0)
    for box in (state.particles.boxes[0], result):
        stored = box.packet["node_count"] * box.weight[0]
        np.testing.assert_array_equal(stored, [[tiny, tiny]])
        assert stored.sum() == 2 * tiny


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("smaller", [1.0, np.nextafter(1.0, 0.0), 1.0 - 2**-52])
def test_asymmetric_survival_floor(device, mode, reverse, smaller):
    """Halving either orientation distinguishes the floor from one ULP below."""
    tiny = np.finfo(float).tiny
    counts = np.array([[2153 / 2048, smaller]])
    if reverse:
        counts = counts[:, ::-1].copy()
    particles = _weighted_flank(counts, 2 * tiny)
    loss = Dilution(DilutionStrategy(np.log(2.0)), algorithm_mode=mode)
    with loss.prepare(
        _build_test_aerosol(particles),
        device=device,
        time_step=1.0,
        statistical_coupling=StatisticalCoupling(),
    ) as owner:
        _capture(owner)
        owner.step()
        # Halfway between the minimum and its predecessor rounds to even.
        expected = counts * tiny
        if expected.min() < tiny:
            with pytest.raises(ValueError, match="statistical event"):
                owner.synchronize()
            return
        result = owner.snapshot().particles.boxes[0]
        np.testing.assert_array_equal(
            result.packet["node_count"] * result.weight[0], expected
        )


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("larger", "smaller"),
    [
        (float.fromhex("0x1.5caeaaaaaaaaap+0"), 4 / 3),
        (2.0, np.nextafter(4 / 3, 0.0)),
    ],
)
def test_rounded_survival_projection(device, mode, reverse, larger, smaller):
    """Both native scaled splits reach the floor despite different products."""
    tiny = np.finfo(float).tiny
    counts = np.array([[larger, smaller]])
    if reverse:
        counts = counts[:, ::-1].copy()
    direct = tiny if smaller == 4 / 3 else np.nextafter(tiny, 0.0)
    assert smaller * tiny * 0.75 == direct
    loss = Dilution(DilutionStrategy(-np.log(0.75)), algorithm_mode=mode)
    state = _build_test_aerosol(_weighted_flank(counts, tiny))
    with loss.prepare(
        state,
        device=device,
        time_step=1.0,
        statistical_coupling=StatisticalCoupling(),
    ) as owner:
        _capture(owner)
        owner.step()
        result = owner.snapshot().particles.boxes[0]
    loss.execute(state, 1.0)
    native = state.particles.boxes[0]
    expected = native.packet["node_count"] * native.weight[0]
    assert expected.min() == tiny
    np.testing.assert_array_equal(
        result.packet["node_count"] * result.weight[0], expected
    )


@pytest.mark.parametrize("ions", [0, 4])
def test_ion_daughter_floor(device, ions):
    """Keep diluted parents and pools when a new point is subnormal."""
    tiny = np.finfo(float).tiny
    state = _parcel(count=15 * tiny)
    state.particles.volume[:] = tiny
    coupling = StatisticalCoupling(
        _inventory(state, [ions * tiny, 0, 0]),
        StatisticalIonConfig(
            production_rate=0.0, recombination=0.0, max_events=16
        ),
    )
    with Dilution(DilutionStrategy(2.3e-14)).prepare(
        state,
        device=device,
        time_step=1e14,
        statistical_coupling=coupling,
        statistical_capacity=16,
        root_seed=5,
    ) as owner:
        _capture(owner)
        owner.step()
        if ions:
            with pytest.raises(ValueError, match="statistical event"):
                owner.synchronize()
            with pytest.raises(RuntimeError, match="fault"):
                owner.checkpoint()
            assert 0 < owner._pipeline.side[1].numpy()[0, 0] < tiny
        else:
            owner.checkpoint()
        counts = owner._session.particles.population.numpy()
        assert np.count_nonzero(counts) == 1
        np.testing.assert_allclose(
            counts.sum() / tiny, 15 * np.exp(-2.3), rtol=1e-14, atol=0
        )


def _rejoin_flank(device, weight, layout="matching"):
    """Transfer matching or distinct flanks with finite endpoint counts."""
    from particula.particles import StatisticalParticleData
    from particula.particles.statistical_exchange import StatisticalExchange

    size = 2 if layout == "two" else 1
    counts = np.full((size, 2), 0.5 / size)
    fit = _weighted_flank(counts, weight)
    other = _weighted_flank(
        counts, weight, mass_scale=1.05 if layout == "different" else 1.0
    )
    fit.boxes[0].packet["exchange_origin"] = np.array([0], dtype=np.int64)
    if layout != "independent":
        other.boxes[0].packet["exchange_origin"] = np.array([0], dtype=np.int64)
    particles = StatisticalParticleData(
        (fit.boxes[0], other.boxes[0]), fit.species, np.ones(2), 2, 1
    )
    exchange = StatisticalExchange(((0, 1, 1.0),))
    return Dilution(DilutionStrategy(0.0)).prepare(
        _build_test_aerosol(particles),
        device=device,
        time_step=1.0,
        statistical_coupling=StatisticalCoupling(exchange=exchange),
    )


@pytest.mark.parametrize("weight", [8e307, np.finfo(float).max / 2, 1.1e308])
@pytest.mark.parametrize("layout", ["matching", "different", "two"])
def test_exchange_combined_flank_total(device, weight, layout):
    """Check a subgroup across local, transferred and merged flanks."""
    with _rejoin_flank(device, weight, layout) as owner:
        _capture(owner)
        population = owner._session.particles.population
        before = population.numpy().copy()
        owner.step()
        if weight > np.finfo(float).max / 2:
            with pytest.raises(ValueError, match="exchange capacity"):
                owner.checkpoint()
            np.testing.assert_array_equal(population.numpy(), before)
            with pytest.raises(RuntimeError, match="fault"):
                owner.step()
            return
        saved = owner.checkpoint()
        with Dilution(DilutionStrategy(0.0)).resume(saved) as replay:
            np.testing.assert_array_equal(
                replay.snapshot().particles.population.sum(1), [0.0, 2 * weight]
            )


def test_exchange_independent_origin_totals(device):
    """Identical flanks from separate origins have independent totals."""
    with _rejoin_flank(device, 1.1e308, "independent") as owner:
        _capture(owner)
        owner.step()
        with Dilution(DilutionStrategy(0.0)).resume(
            owner.checkpoint()
        ) as replay:
            box = replay.snapshot().particles.boxes[1]
            np.testing.assert_array_equal(
                box.packet["count"] * box.weight[box.packet["row"]],
                [1.1e308, 1.1e308],
            )


@pytest.mark.parametrize(
    ("layout", "invalid_count", "message"),
    [
        ("small", np.finfo(float).tiny / 2, "statistical endpoint count"),
        ("matching", 1.1e308, "statistical flank total"),
        ("different", 5.5e307, "statistical subgroup total"),
    ],
)
def test_exchange_invalid_count_checkpoint(layout, invalid_count, message):
    """Reject old canonical endpoint bytes even with valid metadata."""
    from particula.execution.prepared_statistical_pipeline import (
        validate_pipeline,
    )

    with (
        _exchange_small_count("cpu", 0.25)
        if layout == "small"
        else _rejoin_flank("cpu", 8e307, layout)
    ) as owner:
        owner.step()
        saved = owner.checkpoint()
    resident = saved.inner.resident
    payloads = list(resident.payloads)
    for index, item in enumerate(payloads):
        if item.role == "population":
            counts = np.frombuffer(item.data, dtype=item.dtype).copy()
            counts[counts > 0] = invalid_count
            payloads[index] = replace(item, data=counts.tobytes())
    damaged = replace(resident, payloads=tuple(payloads))
    invalid = replace(saved, inner=replace(saved.inner, resident=damaged))
    with pytest.raises(ValueError, match=message):
        validate_pipeline(invalid)
    with pytest.raises(ValueError, match=message):
        Dilution(DilutionStrategy(0.0)).resume(invalid)


def test_independent_collision_products_after_exchange(device):
    """Identical daughters of separate collisions contribute one cross pair."""
    from particula.dynamics.coagulation.tests.statistical_coagulation_test import (
        _process,
    )
    from particula.particles.statistical_exchange import StatisticalExchange

    # Each donor's two members collide before dilution leaves 0.75 daughter.
    # The tiny volume makes each first collision certain for this seed.
    volume = 1e-20
    state = _point_pair(2.0, 2.0, volume)
    process = Coagulation(
        BrownianCoagulationStrategy("particle_resolved")
    ) | Dilution(DilutionStrategy(-np.log(0.75)))
    exchange = StatisticalExchange(((5, 9, 1.0),))
    with process.prepare(
        state,
        device=device,
        time_step=1.0,
        root_seed=83,
        statistical_capacity=4,
        statistical_coupling=StatisticalCoupling(exchange=exchange),
    ) as owner:
        _capture(owner)
        owner.step()
        result = owner.snapshot()
        np.testing.assert_allclose(result.particles.population.sum(1), [0, 1.5])
        # rate() returns a number density tendency, hence two volume factors.
        np.testing.assert_allclose(
            _process().rate(result) * volume**2, [0, -(0.75**2)], rtol=1e-13
        )
        with process.resume(owner.checkpoint()) as resumed:
            np.testing.assert_allclose(
                _process().rate(resumed.snapshot()) * volume**2,
                [0, -(0.75**2)],
                rtol=1e-13,
            )


def test_rejoin_cpu_fractions_on_device(device):
    """Reuniting 1.4 and 0.6 members restores one pair across handoff."""
    from particula.dynamics.coagulation.tests.statistical_coagulation_test import (
        _process,
    )
    from particula.particles.statistical_exchange import StatisticalExchange

    state = _point_pair(2.0, 0.0, 1.0)
    StatisticalExchange(((5, 9, 0.3),)).apply(state.particles, 1.0)
    np.testing.assert_allclose(state.particles.population.sum(1), [1.4, 0.6])
    exchange = StatisticalExchange(((9, 5, 1.0),))
    process = Dilution(DilutionStrategy(0.0))
    with process.prepare(
        state,
        device=device,
        time_step=1.0,
        statistical_capacity=2,
        statistical_coupling=StatisticalCoupling(exchange=exchange),
    ) as owner:
        _capture(owner)
        owner.step()
        result = owner.snapshot()
        np.testing.assert_allclose(
            _process().rate(result), [-1.0, 0.0], rtol=1e-13
        )
        assert len(result.particles.boxes[0].packet["edge_group"]) == 1


def test_split_product_rejoins_after_prepared_restart(device, tmp_path):
    """Copies of one generated point keep their origin through both backends."""
    from particula.particles.statistical_exchange import StatisticalExchange

    state = _point_pair(2.0, 0.0, 1e-20)
    collision = Coagulation(BrownianCoagulationStrategy("particle_resolved"))
    exchange = StatisticalExchange(((5, 9, 0.3), (9, 5, 0.3)))
    with collision.prepare(
        state,
        device=device,
        time_step=1.0,
        statistical_capacity=2,
        statistical_coupling=StatisticalCoupling(exchange=exchange),
    ) as owner:
        _capture(owner)
        owner.step()
        path = tmp_path / "split.npz"
        save_checkpoint(owner.checkpoint(), path)
    with collision.resume(load_checkpoint(path)) as replay:
        _capture(replay)
        replay.run(4)
        result = replay.snapshot()
    first, second = result.particles.boxes
    assert (
        len(first.packet["edge_group"]) == len(second.packet["edge_group"]) == 1
    )
    np.testing.assert_array_equal(
        first.packet["exchange_origin"], second.packet["exchange_origin"]
    )
    StatisticalExchange(((9, 5, 1.0),)).apply(result.particles, 1.0)
    np.testing.assert_allclose(result.particles.population.sum(1), [1.0, 0.0])
    assert len(result.particles.boxes[0].packet["row"]) == 1


def test_checkpoint_product_origin_guard(device):
    """Reject a reused product range or tampered fitted origin on resume."""
    state = _point_pair(2.0, 2.0, 1.0)
    process = Dilution(DilutionStrategy(0.0))
    with process.prepare(
        state, device=device, time_step=1.0, statistical_capacity=2
    ) as owner:
        saved = owner.checkpoint()
    invalid = saved.side[0].copy()
    invalid[1, 0, 4] = invalid[0, 0, 4]
    with pytest.raises(ValueError, match="subgroup"):
        process.resume(replace(saved, side=(invalid, *saved.side[1:])))
    with pytest.raises(ValueError, match="origin counter"):
        process.resume(
            replace(saved, side=(*saved.side[:-1], np.zeros(1, dtype=np.int64)))
        )


@pytest.mark.parametrize("inventory", [1e-6, 1e-12])
def test_source_rejects_unrepresentable_debit(device, inventory):
    """Reject both a lost debit and one rounded beyond the standalone limit."""
    from particula.dynamics.nucleation.tests.statistical_source_test import (
        _scarce_case,
    )

    source, state, per_event = _scarce_case()
    state.gas.concentration[0, 1] = inventory
    debit = per_event[1]
    observed = inventory - (inventory - debit)
    assert abs(observed - debit) > 1e-4 * debit
    with pytest.raises(ValueError, match="representable inventory"):
        source.execute(state, 0.1)
    with source.prepare(
        state, device=device, time_step=0.1, statistical_capacity=4
    ) as owner:
        _capture(owner)
        owner.step()
        with pytest.raises(ValueError, match="representable inventory"):
            owner.snapshot()
        with pytest.raises(RuntimeError, match="fault"):
            owner.checkpoint()


def _matching_birth(weight):
    """Make two flanks of one origin, only the first matching the source."""
    from particula.dynamics import Nucleation
    from particula.dynamics.nucleation.nucleation_strategies import (
        ClosedInterval,
    )
    from particula.dynamics.nucleation.particle_source import (
        get_nucleation_event_mass,
    )
    from particula.dynamics.tests.native_nucleation_test import (
        fixture,
        runnable,
    )
    from particula.particles import (
        StatisticalParticleBox,
        StatisticalParticleData,
    )
    from particula.particles._statistical.condensation_shape import (
        _get_shape_packet,
    )

    state, config = fixture(volume=1e100)
    source = runnable(state, config)
    strategy = source.source_config.strategy
    event = get_nucleation_event_mass(
        strategy.injection_composition.molecule_counts, state.gas.molar_mass
    )
    mass = np.zeros((2, 2, 4))
    mass[0, 1, :2] = event[[2, 1]]
    mass[1] = 2 * mass[0]
    packet = _get_shape_packet(
        np.arange(3),
        state.particles.density,
        np.array([0]),
        np.array([2]),
        np.array([0, 0]),
        mass,
        np.array([[0.0, 0.5], [0.0, 0.49]]),
        np.array([1, 1]),
    )
    state.particles = StatisticalParticleData(
        (StatisticalParticleBox.from_packet(packet, weight=[weight]),),
        ("A", "B", "inert"),
        state.particles.volume,
        capacity=8,
        buffer_capacity=4,
    )
    state.gas.concentration[:] = 2e184
    domain = replace(
        strategy.validity_domain,
        precursor_number_concentration=ClosedInterval(0.0, 1e308),
    )
    strategy = replace(strategy, coefficient=0.05, validity_domain=domain)
    return Nucleation(
        replace(source.source_config, strategy=strategy),
        replace(source.commit_config, maximum_slot_weight=np.finfo(float).max),
        prescribed_saturation=True,
    ), state


@pytest.mark.parametrize("weight", [1.4e308, 1.7e308])
def test_matching_birth_subgroup_total(device, weight):
    """Publish the matching point and precursor debit together or neither."""
    source, state = _matching_birth(weight)
    with source.prepare(
        state,
        device=device,
        time_step=1.0,
        statistical_coupling=StatisticalCoupling(),
    ) as owner:
        _capture(owner)
        prior = owner.checkpoint()
        before = _resident_event_state(owner)
        owner.step()
        if weight == 1.7e308:
            with pytest.raises(ValueError, match="statistical event"):
                owner.checkpoint()
            for new, old in zip(
                _resident_event_state(owner), before, strict=True
            ):
                np.testing.assert_array_equal(new, old)
            with source.resume(prior) as replay:
                for new, old in zip(
                    _resident_event_state(replay), before, strict=True
                ):
                    np.testing.assert_array_equal(new, old)
            return
        with source.resume(owner.checkpoint()) as replay:
            result = replay.snapshot()
    box = result.particles.boxes[0]
    counts = box.packet["node_count"][:, 1] * box.weight[0]
    assert counts.shape == (2,)
    # The precursor contributes one molecule of A per newborn.
    debit = state.gas.concentration[0, 2] - result.gas.concentration[0, 2]
    np.testing.assert_allclose(
        (counts[0] - weight * 0.5) * box.packet["node_mass"][0, 1, 0],
        debit * state.particles.volume[0],
        rtol=1e-14,
        atol=0,
    )
    assert counts[1] == weight * 0.49
    np.testing.assert_allclose(
        result.gas.concentration / state.gas.concentration,
        [[1.0, 0.95, 0.95, 1.0]],
        rtol=1e-14,
        atol=0,
    )


def test_prepared_birth_debits_each_gas_lane(device):
    """An exactly exhausted co-precursor balances each admitted dry species."""
    from particula.dynamics.nucleation.tests.statistical_source_test import (
        _scarce_case,
    )

    source, state, per_event = _scarce_case()
    initial = state.gas.concentration.copy()
    with source.prepare(
        state, device=device, time_step=1.0, statistical_capacity=4
    ) as owner:
        _capture(owner)
        owner.step()
        result = owner.snapshot()
    debit = initial - result.gas.concentration
    np.testing.assert_allclose(debit[0], 0.75 * per_event, rtol=1e-13, atol=0)
    np.testing.assert_allclose(
        result.particles.species_mass_inventory,
        debit[:, ::-1] * result.particles.volume[:, None],
        rtol=1e-13,
        atol=0,
    )


def _assert_continuation(owner, expected):
    """Compare canonical endpoints, forcing, labels and random streams."""
    actual = owner.checkpoint()
    resident = expected.inner.resident
    assert actual.inner.resident.payloads == resident.payloads
    assert actual.inner.extension_state == expected.inner.extension_state
    assert actual.inner.clock == expected.inner.clock
    assert owner.completed_steps == resident.completed_steps
    assert owner.current_time == expected.inner.initial_time + float(
        resident.simulated_time
    )
    for restored, original in zip(actual.side, expected.side, strict=True):
        np.testing.assert_array_equal(restored, original)


def _check_replays(sequence, saved, expected, path):
    """Continue from both memory and disk, including an unchanged pressure."""
    save_checkpoint(saved, path)
    for checkpoint, force in ((saved, False), (load_checkpoint(path), True)):
        with sequence.resume(checkpoint) as replay:
            _assert_continuation(replay, saved)
            if force:
                replay.update_environment(pressure=101325)
                _assert_continuation(replay, saved)
            replay.step()
            _assert_continuation(replay, expected)
            assert replay.snapshot().particles.boxes[0].clock == 2


def test_prepared_evaporation_restart(device, tmp_path):
    """Preserve restart parity and species budgets across a depleted boundary."""
    from particula.execution.tests.nucleation_saturation_test import (
        _evaporation_case,
        _molecules,
    )
    from particula.util.constants import AVOGADRO_NUMBER

    state, source, growth, volume = _evaporation_case()
    sequence = growth | source
    with sequence.prepare(state, device=device, time_step=1, time=10) as owner:
        owner.step()
        saved = owner.checkpoint()
        boundary = owner.snapshot()
        assert owner.current_time == 11
        # All initial A evaporates. Each birth takes one A and two B.
        births = 0.8 * (5e16 + 1.5e17)
        np.testing.assert_allclose(
            _molecules(boundary),
            [9e17 - 2 * births, 2e17 - births],
            rtol=1e-12,
            atol=0,
        )
        with pytest.raises(ValueError, match="precursor_number_concentration"):
            sequence.prepare(boundary, device=device, time_step=1, time=11)
        for steps, elapsed, dt in ((0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 0)):
            resident = replace(
                saved.inner.resident,
                completed_steps=steps,
                simulated_time=elapsed,
            )
            inner = replace(saved.inner, resident=resident, time_step=dt)
            with pytest.raises(
                ValueError, match="precursor_number_concentration"
            ):
                sequence.resume(replace(saved, inner=inner))
        owner.step()
        expected = owner.checkpoint()
        result = owner.snapshot()
        assert owner.current_time == 12
        # Growth can repartition A. Check each species across both phases.
        gas = result.gas.concentration[0, [2, 1]] * volume
        assert np.all(gas >= 0)
        np.testing.assert_allclose(
            result.particles.species_mass_inventory[0] + gas,
            np.array([2e17 * 0.2, 9e17 * 0.1]) * volume / AVOGADRO_NUMBER,
            rtol=1e-12,
            atol=0,
        )

    _check_replays(sequence, saved, expected, tmp_path / "evaporation.npz")


def _precursor_conversion(state, rate, statistical=False):
    """Convert two B into one A at a fixed rate in molecules/m³/s."""
    from particula.dynamics.chemistry import ReactionMechanism
    from particula.dynamics.chemistry.process import GasChemistry
    from particula.dynamics.chemistry.statistical import StatisticalChemistry
    from particula.dynamics.chemistry.tests.mechanism_test import conversion
    from particula.util.constants import AVOGADRO_NUMBER

    record = conversion()
    del record["species"]["gas:C"]
    record["reactions"][0].update(
        reactants={"gas:B": 2},
        products={"gas:A": 1},
        orders={"gas:B": 0},
        rate={
            "type": "constant",
            "k": rate / AVOGADRO_NUMBER,
            "units": "mol/m^3/s",
        },
    )
    if statistical:
        record.update(version=2, basis="mol/m^3-phase")
        return StatisticalChemistry(
            ReactionMechanism(record).bind_statistical(state, {})
        )
    return GasChemistry(ReactionMechanism(record).bind(state.gas))


@pytest.mark.parametrize("statistical", [False, True])
def test_prepared_second_pulse(device, tmp_path, statistical):
    """An earlier conversion replenishes A above the lower bound of 60."""
    from particula.execution.tests.nucleation_saturation_test import (
        _case,
        _molecules,
        _set_precursor_domain,
    )

    state, source, _ = _case(True, gated=False)
    _set_precursor_domain(source, 60, 100)
    sequence = _precursor_conversion(state, 8, statistical) | source
    with sequence.prepare(state, device=device, time_step=1, time=10) as owner:
        # Each second converts 16 B to 8 A. Activation then consumes 25%
        # of A and twice as much B. The two pulses see 72 and 62 A/m³.
        initial = state.particles.population.sum()
        volume = state.particles.volume[0]
        a, b, births = 64.0, 128.0, 0.0
        for step in (1, 2):
            a += 8
            b -= 16
            pulse = 0.25 * a
            births += pulse
            a -= pulse
            b -= 2 * pulse
            owner.step()
            result = owner.snapshot()
            np.testing.assert_allclose(
                _molecules(result), [b, a], rtol=1e-12, atol=0
            )
            np.testing.assert_allclose(
                result.particles.population.sum() - initial,
                births * volume,
                rtol=1e-12,
                atol=0,
            )
            if step == 1:
                saved = owner.checkpoint()
        expected = owner.checkpoint()
    _check_replays(sequence, saved, expected, tmp_path / "second-pulse.npz")


def test_prepared_retained_gas_forcing(device):
    """Only the retained precursor interval can wait for earlier growth."""
    from particula.execution.tests.nucleation_saturation_test import (
        _evaporation_case,
    )

    state, source, growth, _ = _evaporation_case()
    sequence = growth | source
    with sequence.prepare(state, device=device, time_step=1, time=10) as owner:
        owner.step()
        saved = owner.checkpoint()
        with pytest.raises(ValueError, match="precursor_number_concentration"):
            owner.update_gas(owner.snapshot().gas.concentration)
        with pytest.raises(ValueError, match="temperature outside"):
            owner.update_environment(temperature=410, pressure=100000)
        _assert_continuation(owner, saved)
        owner.update_environment(pressure=101325)
        _assert_continuation(owner, saved)
        owner.step()
        assert owner.current_time == 12
        with sequence.resume(saved) as unforced:
            unforced.step()
            _assert_continuation(owner, unforced.checkpoint())


@pytest.mark.parametrize("writer", ["unmapped", "gas", "statistical"])
def test_prepared_inactive_precursor_writer(device, writer):
    """Neither a saturation refresh nor a zero rate changes the precursor."""
    from particula.execution.tests.nucleation_saturation_test import (
        _case,
        _set_precursor_domain,
    )

    state, source, provider = _case(True, gated=writer == "unmapped")
    if writer != "unmapped":
        provider = _precursor_conversion(state, 0, writer == "statistical")
    _set_precursor_domain(source, 50, 100)
    sequence = provider | source
    with sequence.prepare(state, device=device, time_step=1) as owner:
        owner.step()
        saved = owner.checkpoint()
        with pytest.raises(ValueError, match="precursor_number_concentration"):
            owner.update_environment(pressure=100000)
        _assert_continuation(owner, saved)
        with pytest.raises(ValueError, match="precursor_number_concentration"):
            sequence.resume(saved)


@pytest.mark.parametrize("earlier", [True, False])
def test_prepared_source_order(device, earlier):
    """Growth can defer admission but cannot bypass the source domain."""
    from particula.execution.tests.nucleation_saturation_test import (
        _case,
        _molecules,
        _set_precursor_domain,
    )

    state, source, growth = _case(True, transfer=True, gated=False)
    _set_precursor_domain(source, 50, 100)
    # Limit uptake so the first source sees just over 50 A molecules/m³.
    growth.condensation_strategy.diffusion_coefficient = 1e-5
    sequence = growth | source if earlier else source | growth
    with sequence.prepare(state, device=device, time_step=1) as owner:
        owner.step()
        saved = owner.checkpoint()
        assert 0 < _molecules(owner.snapshot())[1] < 50
        if not earlier:
            with pytest.raises(
                ValueError, match="precursor_number_concentration"
            ):
                owner.update_environment(pressure=100000)
            _assert_continuation(owner, saved)
            with pytest.raises(
                ValueError, match="precursor_number_concentration"
            ):
                sequence.resume(saved)
            return

        with sequence.resume(saved) as replay:
            replay.update_environment(pressure=100000)
            # Growth takes up more A. The invalid source cannot consume
            # the unmapped co-reactant B or add newborns.
            before = _resident_event_state(replay)
            replay.step()
            after = _resident_event_state(replay)
            assert 0 < after[0][0, 2] < before[0][0, 2]
            assert after[0][0, 1] == before[0][0, 1]
            np.testing.assert_array_equal(after[2], before[2])
            with pytest.raises(ValueError, match="statistical event"):
                replay.synchronize()
            with pytest.raises(RuntimeError, match="fault"):
                replay.checkpoint()
            with pytest.raises(RuntimeError, match="fault"):
                replay.snapshot()
        _assert_continuation(owner, saved)


def _resident_event_state(owner):
    """Read resident fields only at an explicit test observation boundary."""
    owner._wait()
    particles = owner._session.particles
    return tuple(
        array.numpy().copy()
        for array in (
            owner._session.gas.concentration,
            owner._session.environment.saturation_ratio,
            particles.population,
            particles.charge,
            particles.masses,
            *owner._pipeline.side,
        )
    )


def _assert_event_stop(owner, code):
    """No queued stage may change the first error or the accepted state."""
    before = _resident_event_state(owner)
    assert owner._device_failure.numpy()[0] == code
    owner.run(2)
    after = _resident_event_state(owner)
    assert owner._device_failure.numpy()[0] == code
    for initial, final in zip(before, after, strict=True):
        np.testing.assert_array_equal(final, initial)
    with pytest.raises(
        ValueError, match="positive vapor pressure|invalid derived"
    ):
        owner.synchronize()


def test_statistical_gate_first_refresh(device, monkeypatch):
    """Bind the precursor before any setup refresh, including on resume."""
    from particula.execution import prepared_updates
    from particula.execution.tests.nucleation_saturation_test import _case
    from particula.gas import ConstantVaporPressureStrategy

    bound = []
    original = prepared_updates.bind_refresh

    def record(prepared, gas, environment, failure, gated_precursor):
        bound.append(gated_precursor)
        return original(prepared, gas, environment, failure, gated_precursor)

    monkeypatch.setattr(prepared_updates, "bind_refresh", record)
    state, source, provider = _case(True)
    sequence = source | provider
    with sequence.prepare(state, device=device, time_step=1) as owner:
        saved = owner.checkpoint()
    with sequence.resume(saved) as owner:
        owner.step()
        assert owner.snapshot().particles.population.sum() == pytest.approx(6)
    assert bound == [2, 2]

    # Invalid initial data must leave the supplied ratio intact.
    state.gas.concentration[:, 2] = 5
    provider.condensation_strategy.vapor_pressure_strategy[2] = (
        ConstantVaporPressureStrategy(1e-304)
    )
    with sequence.prepare(state, device=device, time_step=1) as owner:
        owner._wait()
        assert owner._session.environment.saturation_ratio.numpy()[0, 2] == 2
        _assert_event_stop(owner, 17)


@pytest.mark.parametrize("mode", ["warm", "dilution"])
@pytest.mark.parametrize("capture", [False, True])
def test_statistical_gate_stops_queued_events(device, mode, capture):
    """Exercise stale demand and dependent gas loss after a failed refresh."""
    from particula.execution.tests.nucleation_saturation_test import _cold_case
    from particula.util.constants import GAS_CONSTANT

    if capture and device == "cpu":
        pytest.skip("CUDA capture only")
    state, sequence = _cold_case(True)
    source, provider = sequence._leaf_processes()
    laws = provider.condensation_strategy.vapor_pressure_strategy
    if mode == "dilution":
        sequence = source | Dilution(DilutionStrategy(np.log(4))) | provider
    with sequence.prepare(state, device=device, time_step=1) as owner:
        if capture:
            _capture(owner)
        if mode == "warm":
            # Leave a positive precursor in the previous demand workspace.
            owner.step()
            result = owner.snapshot()
            assert result.particles.population.sum() == pytest.approx(6)
            gas = result.gas
            temperature = state.environment.temperature[0]
            gas.concentration[:, 2] = (
                4
                * laws[2].pure_vapor_pressure(temperature)
                * gas.molar_mass[2]
                / (GAS_CONSTANT * temperature)
            )
            owner.update_gas(gas.concentration)
        owner.update_environment(temperature=1.5)
        _assert_event_stop(owner, 16)


@pytest.mark.parametrize("stage", ["collision", "ions", "exchange"])
def test_statistical_failure_protects_sidecars(device, stage):
    """Stop stochastic counters, labels and free pools after a prior fault."""
    coupling = None
    capacity = 4
    if stage == "exchange":
        particles, ions, exchange, _ = _network()
        state = _build_test_aerosol(particles)
        coupling = StatisticalCoupling(ions, exchange=exchange)
        process = Dilution(DilutionStrategy(0.1))
    elif stage == "ions":
        state = _parcel(count=200)
        coupling = StatisticalCoupling(
            _inventory(state, [1, 0, 3]), StatisticalIonConfig(cleanup=True)
        )
        process = Dilution(
            DilutionStrategy(0.5), statistical_survival="binomial"
        )
    else:
        from particula.execution.tests.prepared_statistical_coagulation_test import (
            _make_case,
        )

        collision, state = _make_case()
        process = collision | Dilution(DilutionStrategy(0.0))
        capacity = 48
    with process.prepare(
        state,
        device=device,
        time_step=0.5,
        statistical_capacity=capacity,
        statistical_coupling=coupling,
    ) as owner:
        _capture(owner)
        with owner._scope():
            owner._device_failure.assign(np.array([17], dtype=np.int32))
        _assert_event_stop(owner, 17)


def test_grouped_pipeline_entry_cutoff(device):
    """A tiled sum of eleven 1/11 weights can lose the first event."""
    from particula.particles.tests.statistical_particle_data_test import (
        _build_test_aerosol as build_aerosol,
    )
    from particula.particles.tests.statistical_particle_data_test import (
        _fit_test_population,
        _make_resolved_population,
    )

    source = _make_resolved_population(
        np.ones((1, 11, 3)) * 1e-18,
        np.full((1, 11), 1 / 11),
        np.zeros((1, 11)),
        [2e-14],
    )
    state = build_aerosol(_fit_test_population(source, capacity=11))
    collision = Coagulation(
        BrownianCoagulationStrategy("particle_resolved"),
        statistical_max_batch_size=8,
        statistical_max_events=16,
    )
    pipeline = collision | Dilution(DilutionStrategy(0.0))
    with pipeline.prepare(
        state,
        device=device,
        time_step=1e5,
        statistical_capacity=32,
        root_seed=83,
    ) as owner:
        _capture(owner)
        owner.step()
        result = owner.snapshot().particles
        np.testing.assert_allclose(result.population.sum(), 10 / 11, rtol=1e-14)
        np.testing.assert_allclose(
            result.species_mass_inventory,
            state.particles.species_mass_inventory,
            rtol=2e-13,
            atol=0,
        )
