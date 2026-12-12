"""Independent budgets, replay and failure boundaries for statistical cycles."""

from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from particula.dynamics import Dilution, DilutionStrategy
from particula.dynamics.chemistry.tests.statistical_test import _get_gas_growth
from particula.dynamics.ions.statistical import StatisticalIonInventory
from particula.dynamics.ions.tests.statistical_ions_test import (
    _inventory,
    _parcel,
)
from particula.execution.cpu_restart import (
    load_cpu_checkpoint,
    save_cpu_checkpoint,
)
from particula.execution.cpu_simulation import CPUSimulation
from particula.execution.statistical_coupling import (
    StatisticalCoupling,
    StatisticalIonConfig,
)
from particula.gpu.statistical_exchange import WarpStatisticalExchange
from particula.particles.statistical_exchange import StatisticalExchange
from particula.particles.tests.statistical_particle_data_test import (
    _build_test_aerosol,
)


def _network():
    """Construct three charge classes in unequal volumes with no buffer."""
    particles = _parcel().particles
    particles.boxes = tuple(
        _parcel(charge=(charge,), count=count).particles.boxes[0]
        for charge, count in ((-1, 3), (0, 5), (2, 7))
    )
    particles.box_ids = (51, 12, 7)
    particles.volume = np.array([0.1, 1.0, 2.0])
    ions = StatisticalIonInventory.from_particles(
        particles, 1, 2, counts=np.arange(9.0).reshape(3, 3)
    )
    exchange = StatisticalExchange(
        ((51, 12, 0.5), (12, 7, 0.75), (7, 51, 0.125))
    )
    matrix = np.array([[0.5, 0, 0.125], [0.5, 0.25, 0], [0, 0.75, 0.875]])
    return particles, ions, exchange, matrix


def _check_transport(before, after, matrix):
    """Check extensive quantities without air-volume normalization."""
    for field in (
        "species_mass_inventory",
        "water_mass_inventory",
        "charge_inventory",
    ):
        np.testing.assert_allclose(
            getattr(after, field),
            matrix @ getattr(before, field),
            rtol=2e-13,
            atol=0,
        )
    np.testing.assert_allclose(
        after.population.sum(1),
        matrix @ before.population.sum(1),
        rtol=2e-13,
        atol=0,
    )
    np.testing.assert_array_equal(before.volume, after.volume)


@pytest.mark.parametrize("device", ["numpy", "cpu", "cuda:0"])
def test_closed_network(device):
    """No same-step transshipment, including repeated and recaptured steps."""
    particles, ions, exchange, matrix = _network()
    original = particles.copy()
    if device == "numpy":
        pools = ions
        for _ in range(4):
            pools = exchange.apply(particles, 1, pools)
        result = particles
    else:
        if device.startswith("cuda") and not wp.is_cuda_available():
            pytest.skip("CUDA unavailable")
        owner = WarpStatisticalExchange(
            particles, exchange, device=device, time_step=1, ions=ions
        )
        owner.step()
        saved = owner.checkpoint()
        owner = WarpStatisticalExchange.resume(saved)
        if device.startswith("cuda"):
            with wp.ScopedCapture(device=device) as capture:
                owner.step()
            for _ in range(3):
                wp.capture_launch(capture.graph)
        else:
            for _ in range(3):
                owner.step()
        result, pools = owner.snapshot()
        np.testing.assert_array_equal(saved.weights, matrix)
        with pytest.raises(ValueError, match="weights"):
            WarpStatisticalExchange.resume(replace(saved, weights=matrix * 0.5))
    expected = np.linalg.matrix_power(matrix, 4)
    _check_transport(original, result, expected)
    np.testing.assert_allclose(
        pools.counts, expected @ ions.counts, rtol=2e-14, atol=0
    )
    assert all(len(box.weight) == 1 for box in result.boxes)


def test_full_transfer_and_invalid_edges():
    """A drained box has no surviving ghost particles or unbound ion pools."""
    particles, ions, exchange, _ = _network()
    before = particles.copy()
    for plan in (
        exchange,
        StatisticalExchange(((51, 99, 0.2),)),
        StatisticalExchange(((7, 12, -0.1),)),
    ):
        with pytest.raises(ValueError):
            plan.apply(particles, 2, ions)
    _check_transport(before, particles, np.eye(3))
    pools = StatisticalExchange(((51, 7, 1.0),)).apply(particles, 1, ions)
    assert len(particles.boxes[0].weight) == 0
    np.testing.assert_array_equal(pools.counts[0], 0)
    _check_transport(
        before, particles, np.array([[0.0, 0, 0], [0, 1, 0], [1, 0, 1]])
    )


def test_cpu_network_restart(tmp_path):
    """Repeated dilution and transfer preserve particle and pool alignment."""
    particles, ions, exchange, matrix = _network()
    process = Dilution(DilutionStrategy(0.125))
    owner = CPUSimulation(
        _build_test_aerosol(particles),
        process,
        time_step=1.0,
        statistical_coupling=StatisticalCoupling(ions, exchange=exchange),
    )
    owner.step(1)
    path = tmp_path / "network.pcr"
    save_cpu_checkpoint(owner.checkpoint(), path)
    replay = CPUSimulation.resume(load_cpu_checkpoint(path), process)
    replay.step(2)
    owner.step(2)
    expected = matrix @ matrix * np.exp(-0.25)
    _check_transport(particles, owner.snapshot().particles, expected)
    np.testing.assert_allclose(
        owner.ion_inventory.counts, expected @ ions.counts, rtol=2e-14
    )
    np.testing.assert_array_equal(
        owner.ion_inventory.counts, replay.ion_inventory.counts
    )
    np.testing.assert_array_equal(
        owner.snapshot().particles.population,
        replay.snapshot().particles.population,
    )
    assert all(box.clock == 2 for box in replay.snapshot().particles.boxes)


def test_cpu_coupled_growth_clock():
    """Each process sees one accepted start clock on the same candidate."""
    state, chemistry, growth = _get_gas_growth()
    process = chemistry | growth | Dilution(DilutionStrategy(0.2))
    owner = CPUSimulation(state, process, time_step=0.01)
    owner.step(0.01)
    result = owner.snapshot()
    assert result.particles.boxes[0].clock == 0.01
    assert state.particles.boxes[0].clock == 0
    np.testing.assert_allclose(
        result.particles.population.sum(),
        state.particles.population.sum() * np.exp(-0.002),
        rtol=1e-14,
        atol=0,
    )


def test_cpu_ion_failure_and_replay(tmp_path):
    """A failed last process rolls back dilution, gas, RNG and free ions."""
    state = _parcel(count=0.25)
    ions = _inventory(state, [1, 0, 0])
    process = Dilution(DilutionStrategy(1e-8))
    owner = CPUSimulation(
        state,
        process,
        time_step=10000,
        statistical_coupling=StatisticalCoupling(
            ions, StatisticalIonConfig(max_events=1)
        ),
    )
    with pytest.raises(RuntimeError, match="ion event budget exhausted"):
        owner.step(10000)
    assert owner.time == 0
    np.testing.assert_array_equal(
        owner.snapshot().gas.concentration, state.gas.concentration
    )
    np.testing.assert_array_equal(
        owner.snapshot().particles.boxes[0].rng, state.particles.boxes[0].rng
    )
    np.testing.assert_array_equal(owner.ion_inventory.counts, ions.counts)
    owner = CPUSimulation(
        state,
        process,
        time_step=10000,
        statistical_coupling=StatisticalCoupling(
            ions, StatisticalIonConfig(max_events=8)
        ),
    )
    owner.step(10000)
    assert owner.ion_inventory.counts[0, 0] == 0
    np.testing.assert_allclose(
        owner.snapshot().particles.charge_inventory,
        [np.exp(-1e-4)],
        rtol=1e-14,
        atol=0,
    )
    save_cpu_checkpoint(owner.checkpoint(), tmp_path / "ions.pcr")
    replay = CPUSimulation.resume(
        load_cpu_checkpoint(tmp_path / "ions.pcr"), process
    )
    replay.step(20000)
    assert replay.ion_inventory.counts[0, 0] == 0
    np.testing.assert_allclose(
        replay.snapshot().particles.charge_inventory,
        [np.exp(-2e-4)],
        rtol=1e-14,
        atol=0,
    )


def test_source_collision_loss_restart(tmp_path):
    """A live source buffer and per-box random counters survive restart."""
    from particula.dynamics import BrownianCoagulationStrategy, Coagulation
    from particula.dynamics.tests.native_nucleation_test import (
        fixture,
        runnable,
    )
    from particula.execution.tests.prepared_restart_capture_test import scenario
    from particula.particles import StatisticalParticleData

    state, config = fixture(capacity=8)
    source = runnable(state, config)
    resolved = state.particles
    resolved.population[:] = 0
    resolved.masses[:] = 0
    state.particles = StatisticalParticleData.from_resolved(
        resolved, species=("A", "B", "inert"), capacity=8, buffer_capacity=4
    )
    collision = Coagulation(BrownianCoagulationStrategy("particle_resolved"))
    _, wall, _ = scenario("coupled_spherical")
    sequence = source | collision | wall | Dilution(DilutionStrategy(0.1))
    owner = CPUSimulation(state, sequence, time_step=1e-4)
    owner.step(1e-4)
    first = owner.snapshot().particles
    assert first.population.sum() > 0
    assert 2 in first.boxes[0].role
    path = tmp_path / "source.pcr"
    save_cpu_checkpoint(owner.checkpoint(), path)
    saved = load_cpu_checkpoint(path)
    replay = CPUSimulation.resume(saved, sequence)
    owner.step(2e-4)
    replay.step(2e-4)
    assert replay.snapshot().particles.boxes[0].clock == 2e-4
    for (_, actual), (_, expected) in zip(
        replay.checkpoint().state[1], owner.checkpoint().state[1], strict=True
    ):
        np.testing.assert_array_equal(actual, expected)
    collision.algorithm_mode = "reference"
    with pytest.raises(ValueError, match="configuration"):
        CPUSimulation.resume(saved, sequence)


def test_fitted_exchange_cdfs():
    """A closed transfer preserves the full continuous shape at the receiver."""
    from particula.dynamics.condensation.tests.statistical_condensation_test import (
        _make_case,
    )
    from particula.particles import StatisticalParticleData

    growth, state, _ = _make_case(compressed=True)
    growth.execute(state, 3e-4)
    source = state.particles
    particles = StatisticalParticleData(
        (source.boxes[0], source.copy().boxes[0]),
        source.species,
        np.array([0.4, 1.0]),
        source.capacity,
        3,
        (5, 9),
    )
    particles.boxes[1].weight *= 2
    diameter = np.linspace(50e-9, 145e-9, 64)
    fraction = np.linspace(0, 1, 101)
    original = particles.get_distributions(0, diameter, fraction)
    StatisticalExchange(((5, 9, 0.375),)).apply(particles, 1.0)
    for index, factor in enumerate([0.625, 2.375]):
        current = particles.get_distributions(index, diameter, fraction)
        for key in original:
            np.testing.assert_allclose(
                current[key], factor * original[key], rtol=2e-12, atol=0
            )


def test_exchange_reordered_cuda_streams():
    """Two independent streams agree after a permutation of physical IDs."""
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    device = "cuda:0"
    particles, ions, exchange, matrix = _network()
    streams = [wp.Stream(device) for _ in range(2)]
    runs = []
    for order, stream in zip(((0, 1, 2), (2, 0, 1)), streams, strict=True):
        local = particles.copy()
        local.box_ids = tuple(particles.box_ids[i] for i in order)
        local.boxes = tuple(particles.boxes[i] for i in order)
        local.volume = particles.volume[list(order)]
        pools = replace(
            ions, box_ids=local.box_ids, counts=ions.counts[list(order)]
        )
        with wp.ScopedStream(stream):
            owner = WarpStatisticalExchange(
                local, exchange, device=device, time_step=1, ions=pools
            )
            owner.step()
            owner.step()
        runs.append((owner, order))
    for (owner, order), stream in zip(runs, streams, strict=True):
        with wp.ScopedStream(stream):
            state, pools = owner.snapshot()
        np.testing.assert_allclose(
            pools.counts,
            (matrix @ matrix @ ions.counts)[list(order)],
            rtol=1e-14,
        )
        np.testing.assert_allclose(
            state.charge_inventory,
            (matrix @ matrix @ particles.charge_inventory)[list(order)],
            rtol=1e-14,
        )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_native_grid_map(device):
    """Validate the native map once and freeze its enabled particle edges."""
    from particula.execution.communication import (
        CommunicationConfiguration,
        CommunicationMap,
        CommunicationMapForm,
        CommunicationTransportMode,
        PrescribedVolumeUpdate,
    )

    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    particles, ions, _, _ = _network()
    rates = wp.array([0.25, 0.5, 0.7], dtype=wp.float64, device=device)
    graph = CommunicationMap(
        CommunicationMapForm.ONE_DIMENSIONAL,
        CommunicationTransportMode.PARTICLES,
        3,
        wp.array([0, 1, 2], dtype=wp.int32, device=device),
        wp.array([1, 2, 1], dtype=wp.int32, device=device),
        wp.array([1, 1, 0], dtype=wp.int32, device=device),
        rates,
    )
    config = CommunicationConfiguration(graph, PrescribedVolumeUpdate(None), ())
    owner = WarpStatisticalExchange.from_communication(
        particles, config, time_step=1.0, device=device, ions=ions
    )
    for invalid in (
        replace(
            config,
            communication_map=replace(
                graph,
                transport_mode=CommunicationTransportMode.GAS_AND_PARTICLES,
            ),
        ),
        replace(
            config,
            prescribed_volume=PrescribedVolumeUpdate(
                wp.array(particles.volume, dtype=wp.float64, device=device)
            ),
        ),
    ):
        with pytest.raises(NotImplementedError, match="fixed volumes"):
            WarpStatisticalExchange.from_communication(
                particles, invalid, time_step=1.0, device=device, ions=ions
            )
    rates.zero_()
    owner.step()
    after, pools = owner.snapshot()
    expected = np.array([[0.75, 0, 0], [0.25, 0.5, 0], [0, 0.5, 1]])
    _check_transport(particles, after, expected)
    np.testing.assert_allclose(pools.counts, expected @ ions.counts, rtol=1e-14)


def test_atomic_ion_forcing_and_material_guards(tmp_path):
    """Reject an invalid thermal update and protect reserved ion columns."""
    from particula.dynamics.chemistry.tests.statistical_test import (
        _fit,
        experiment,
    )

    state = _parcel()
    ions = _inventory(state, [0, 0, 0])
    process = Dilution(DilutionStrategy(0.0))
    owner = CPUSimulation(
        state,
        process,
        time_step=1.0,
        statistical_coupling=StatisticalCoupling(ions, StatisticalIonConfig()),
    )
    with pytest.raises(ValueError, match="LF2013"):
        owner.update_statistical_forcing(concentration=0.0, temperature=310.0)
    np.testing.assert_array_equal(
        owner.snapshot().gas.concentration, state.gas.concentration
    )
    owner.update_statistical_forcing(concentration=1e-8, pressure=101325.0)
    path = tmp_path / "forcing.pcr"
    save_cpu_checkpoint(owner.checkpoint(), path)
    replay = CPUSimulation.resume(load_cpu_checkpoint(path), process)
    np.testing.assert_array_equal(replay.snapshot().gas.concentration, 1e-8)
    state, resolved, columns = experiment("bulk")
    chemistry = _fit(state, resolved, columns)
    pools = StatisticalIonInventory.from_particles(state.particles, 1, 2)
    with pytest.raises(ValueError, match="reserved"):
        CPUSimulation(
            state,
            chemistry,
            time_step=0.1,
            statistical_coupling=StatisticalCoupling(ions=pools),
        )


def test_native_growth_retains_composition_before_reaction():
    """Earlier condensation must preserve distinct fitted reaction sites."""
    from particula.dynamics.chemistry.tests.statistical_test import (
        _get_mixed_bulk,
        _get_particle_growth,
    )

    state, chemistry = _get_mixed_bulk()
    state.gas.partitioning[0] = True
    growth = _get_particle_growth(state)
    owner = CPUSimulation(state, growth | chemistry, time_step=1e-8)
    owner.step(1e-8)
    result = owner.snapshot()
    chemistry.execute(state, 1e-8)
    np.testing.assert_allclose(
        result.particles.species_mass_inventory[:, 1],
        state.particles.species_mass_inventory[:, 1],
        rtol=1e-6,
        atol=0,
    )
    for actual, expected in zip(
        result.particles.boxes, state.particles.boxes, strict=True
    ):
        np.testing.assert_array_equal(
            actual.packet["node_count"], expected.packet["node_count"]
        )


def test_statistical_diagnostics_preserve_cpu_restart_identity():
    """Prior direct sink results must not change a native restart signature."""
    from particula.execution.cpu_configuration import cpu_process_identity

    process = Dilution(DilutionStrategy(0.1))
    initial = cpu_process_identity(process)
    assert ("last_statistical_sink", None) in initial[2]
    process.execute(_parcel(), 0.5)
    assert process.last_statistical_sink is not None
    assert cpu_process_identity(process) == initial
