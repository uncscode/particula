"""Independent budgets, replay and failure boundaries for statistical cycles."""

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import warp as wp

from particula.dynamics import (
    Dilution,
    DilutionStrategy,
    SphericalWallLossStrategy,
    WallLoss,
)
from particula.dynamics.chemistry.tests.statistical_test import _get_gas_growth
from particula.dynamics.ions.statistical import StatisticalIonInventory
from particula.dynamics.ions.tests.statistical_ions_test import (
    _inventory,
    _parcel,
)
from particula.dynamics.statistical_loss import get_loss_layout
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
from particula.particles import ParticleData, StatisticalParticleData
from particula.particles.statistical_exchange import (
    StatisticalExchange,
    mix_statistical_particles,
)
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


@pytest.mark.parametrize("device", ["numpy", "cpu", "cuda:0"])
@pytest.mark.parametrize(
    "boxes,count", [(5, 179.0), (6, 107.0), (5, np.nextafter(179.0, 0.0))]
)
def test_reunited_flank_binomial_loss(device, boxes, count):
    """Reuniting all fragments preserves both integers and their neighbors."""
    occupied = np.eye(boxes, 1)
    resolved = ParticleData(
        masses=occupied[:, :, None] * np.array([1e-18, 0.2e-18]),
        population=occupied * count,
        charge=-occupied,
        density=np.array([1500.0, 1000.0]),
        volume=np.ones(boxes),
        distribution_type="particle_resolved",
    )
    particles = StatisticalParticleData.from_resolved(
        resolved, species=("org",), water_index=1, capacity=1, buffer_capacity=0
    )
    original = particles.copy()
    others = range(1, boxes)
    StatisticalExchange(tuple((0, i, 1 / boxes) for i in others)).apply(
        particles, 1.0
    )
    # Add the actual binary64 fragments as exact rationals, rounding once.
    split = get_loss_layout(particles)
    expected = float(
        sum(Fraction(split.box_arrays(i)[1][0]) for i in range(boxes))
    )
    assert expected == count
    reunion = StatisticalExchange(tuple((i, 0, 1.0) for i in others))
    if device == "numpy":
        reunion.apply(particles, 1.0)
    else:
        if device.startswith("cuda") and not wp.is_cuda_available():
            pytest.skip("CUDA unavailable")
        owner = WarpStatisticalExchange(
            particles, reunion, device=device, time_step=1
        )
        owner.step()
        wp.synchronize_device(device)
        particles, _ = owner.snapshot()
    _check_transport(original, particles, np.eye(boxes))
    np.testing.assert_array_equal(
        get_loss_layout(particles).box_arrays(0)[1], [expected]
    )
    loss = Dilution(DilutionStrategy(0.05), statistical_survival="binomial")
    if expected.is_integer():
        loss.execute(_build_test_aerosol(particles), 1.0)
        assert particles.boxes[0].rng[1] == expected
    else:
        with pytest.raises(ValueError, match="integral cohort counts"):
            loss.execute(_build_test_aerosol(particles), 1.0)
        assert all(box.rng[1] == 0 for box in particles.boxes)


def _full_receiver(weight, donor=(2.0, 4.0)):
    """Fill both receiver rows so the incoming flanks must share them."""
    resolved = ParticleData(
        masses=np.array(
            [
                [[1.0e-18, 0.2e-18], [2.0e-18, 0.4e-18]],
                [[1.2e-18, 0.25e-18], [2.5e-18, 0.5e-18]],
            ]
        ),
        population=np.array([[weight, weight], donor]),
        charge=np.array([[0.0, 1.0], [-1.0, 0.0]]),
        density=np.array([1500.0, 1000.0]),
        volume=np.array([0.4, 1.6]),
        distribution_type="particle_resolved",
    )
    return StatisticalParticleData.from_resolved(
        resolved, species=("org",), water_index=1, capacity=2, buffer_capacity=0
    )


def _half_transfer(particles, device):
    """Observe the same half-transfer through native and fixed-catalog paths."""
    matrix = np.array([[1.0, 0.5], [0.0, 0.5]])
    if device == "numpy":
        moved = mix_statistical_particles(particles, matrix)
    else:
        if device.startswith("cuda") and not wp.is_cuda_available():
            pytest.skip("CUDA unavailable")
        owner = WarpStatisticalExchange(
            particles,
            StatisticalExchange(((1, 0, 0.5),)),
            device=device,
            time_step=1,
        )
        owner.step()
        wp.synchronize_device(device)
        moved, _ = owner.snapshot()
    _check_transport(particles, moved, matrix)
    return moved


@pytest.mark.parametrize("weight", [32, 47, 49, 50, 64, 98])
@pytest.mark.parametrize("device", ["numpy", "cpu", "cuda:0"])
def test_shared_row_binomial_dilution(weight, device):
    """Half of two and four members must arrive as exactly one and two."""
    particles = _full_receiver(weight)
    moved = _half_transfer(particles, device)
    layout = get_loss_layout(moved)
    np.testing.assert_array_equal(
        layout.box_arrays(0)[1], [weight, weight, 1, 2]
    )
    np.testing.assert_array_equal(layout.box_arrays(1)[1], [1, 2])
    receiver = moved.boxes[0]
    np.testing.assert_array_equal(receiver.row_ids, particles.boxes[0].row_ids)
    packet = receiver.packet
    np.testing.assert_array_equal(packet["row"], [0, 0, 1, 1])
    np.testing.assert_array_equal(packet["exchange_origin"], [0, 2, 1, 3])
    np.testing.assert_array_equal(packet["draws"], [1, 1, 1, 1])
    assert not packet["controller"]
    dilution = Dilution(DilutionStrategy(0.05), statistical_survival="binomial")
    dilution.execute(_build_test_aerosol(moved), 1.0)
    assert [box.rng[1] for box in moved.boxes] == [2 * weight + 3, 3]


def _affine_receiver(weight, pair):
    """Give the first local flank two distinct masses and a diagnostic budget."""
    from particula.particles._statistical.condensation_shape import (
        _get_condensation_shape,
        _get_shape_packet,
    )

    particles = _full_receiver(weight)
    box = particles.boxes[0]
    packet = _get_condensation_shape(box.packet)
    mass = packet["node_mass"]
    mass[0, 0] = mass[0, 1] / 2
    count = packet["node_count"]
    count[0] = pair
    box.packet = _get_shape_packet(
        packet["registry"],
        packet["rho"],
        packet["row"],
        packet["charge"],
        packet["edge_group"],
        mass,
        count,
        np.array([7, 3]),
        controller=True,
    )
    box.allocation[:] = [0.3, 0.2]
    return particles


@pytest.mark.parametrize("device", ["numpy", "cpu", "cuda:0"])
@pytest.mark.parametrize(
    "weight,pair,expected",
    [
        (3, (0.11341333333333334, 0.21991999999999998), 1.0),
        (5, (0.068, 0.13199999999999998), np.nextafter(1.0, 0.0)),
        (5, (0.067, 0.13299999999999998), np.nextafter(1.0, 0.0)),
        (
            49,
            (0.006959183673469388, 0.013448979591836732),
            np.nextafter(1.0, 0.0),
        ),
    ],
)
def test_shared_row_affine_receiver(device, weight, pair, expected):
    """Preserve the local loss decision even when an arrival forces repacking."""
    particles = _affine_receiver(weight, pair)
    assert get_loss_layout(particles).box_arrays(0)[1][0] == expected
    moved = _half_transfer(particles, device)
    box = moved.boxes[0]
    np.testing.assert_array_equal(
        get_loss_layout(moved).box_arrays(0)[1], [expected, weight, 1, 2]
    )
    if weight != 49:
        np.testing.assert_array_equal(box.packet["node_count"][0], pair)
    np.testing.assert_array_equal(box.packet["draws"], [7, 3, 1, 1])
    np.testing.assert_array_equal(box.allocation, particles.boxes[0].allocation)
    assert box.packet["controller"]
    dilution = Dilution(DilutionStrategy(0.05), statistical_survival="binomial")
    if expected == 1:
        dilution.execute(_build_test_aerosol(moved), 1.0)
        assert [b.rng[1] for b in moved.boxes] == [weight + 4, 3]
    else:
        with pytest.raises(ValueError, match="integral cohort counts"):
            dilution.execute(_build_test_aerosol(moved), 1.0)
        assert all(b.rng[1] == 0 for b in moved.boxes)


def test_affine_donor_transfer():
    """Scale the original physical total for both the retained and moved part."""
    particles = _affine_receiver(3, (0.15, 1.0 / 3.0 - 0.15))
    matrix = np.array([[0.6, 0.0], [0.4, 1.0]])
    moved = mix_statistical_particles(particles, matrix)
    _check_transport(particles, moved, matrix)
    layout = get_loss_layout(moved)
    assert layout.box_arrays(0)[1][0] == 0.6
    assert layout.box_arrays(1)[1][2] == 0.4
    for field, source in particles.boxes[0].packet.items():
        assert not np.shares_memory(moved.boxes[0].packet[field], source)
    # The same origin and shape return to the original box as one flank.
    reunited = mix_statistical_particles(
        moved, np.array([[1.0, 1.0], [0.0, 0.0]])
    )
    assert get_loss_layout(reunited).box_arrays(0)[1][0] == 1.0


@pytest.mark.parametrize(
    "count", [0.5, np.nextafter(1.0, 0.0), np.nextafter(1.0, 2.0)]
)
def test_shared_row_fractional_count(count):
    """Dividing the predecessor of one by three can mask a fractional count."""
    particles = _full_receiver(3, donor=(count, 2.0))
    StatisticalExchange(((1, 0, 1.0),)).apply(particles, 1.0)
    assert get_loss_layout(particles).box_arrays(0)[1][2] == count
    dilution = Dilution(DilutionStrategy(0.05), statistical_survival="binomial")
    with pytest.raises(ValueError, match="integral cohort counts"):
        dilution.execute(_build_test_aerosol(particles), 1.0)
    assert all(box.rng[1] == 0 for box in particles.boxes)


@pytest.mark.parametrize("device", ["numpy", "cpu", "cuda:0", "numpy-affine"])
def test_shared_row_coupled_wall_loss(device):
    """The second draw precedes the first genuinely fractional transfer."""
    if device == "numpy-affine":
        particles = _affine_receiver(3, (0.15, 1.0 / 3.0 - 0.15))
        expected = [1, 3, 1, 2]
    else:
        particles = _full_receiver(49)
        expected = [49, 49, 1, 2]
    for box in particles.boxes:
        box.rng[:] = [2026, 0]
    state = _build_test_aerosol(particles)
    loss = WallLoss(
        SphericalWallLossStrategy(
            wall_eddy_diffusivity=1e-4,
            chamber_radius=1.0,
            distribution_type="particle_resolved",
        ),
        statistical_survival="binomial",
    )
    coupling = StatisticalCoupling(exchange=StatisticalExchange(((1, 0, 0.5),)))
    if device.startswith("numpy"):
        simulation = CPUSimulation(
            state, loss, time_step=1.0, statistical_coupling=coupling
        )
        simulation.step(1.0)
        first = simulation.snapshot().particles
        simulation.step(2.0)
        second = simulation.snapshot().particles
        with pytest.raises(ValueError, match="integral cohort counts"):
            simulation.step(3.0)
    else:
        if device.startswith("cuda") and not wp.is_cuda_available():
            pytest.skip("CUDA unavailable")
        with loss.prepare(
            state,
            device=device,
            time_step=1.0,
            root_seed=2026,
            statistical_coupling=coupling,
            statistical_capacity=4,
        ) as resident:
            resident.run(1)
            resident.synchronize()
            first = resident.snapshot().particles
            resident.run(1)
            resident.synchronize()
            second = resident.snapshot().particles
    np.testing.assert_array_equal(
        get_loss_layout(first).box_arrays(0)[1], expected
    )
    np.testing.assert_array_equal(
        get_loss_layout(second).box_arrays(1)[1], [0.5, 1]
    )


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


def _saturation_case():
    """Bind a gated source and a conversion that changes both precursors."""
    from particula.dynamics.chemistry import ReactionMechanism
    from particula.dynamics.chemistry.process import GasChemistry
    from particula.dynamics.chemistry.tests.mechanism_test import conversion
    from particula.dynamics.tests.native_nucleation_test import (
        fixture,
        runnable,
    )
    from particula.particles import StatisticalParticleData

    state, config = fixture()
    source = runnable(state, config)
    state.particles = StatisticalParticleData.from_resolved(
        state.particles, species=("A", "B", "inert"), capacity=4
    )
    mechanism = conversion()
    del mechanism["species"]["gas:C"]
    mechanism["reactions"][0].update(
        reactants={"gas:B": 2}, products={"gas:A": 1}
    )
    chemistry = GasChemistry(ReactionMechanism(mechanism).bind(state.gas))
    return state, source, chemistry


def _particle_reaction(state, case):
    """Bind uptake or a particle-only conversion to the source materials."""
    from particula.dynamics.chemistry.statistical import StatisticalChemistry
    from particula.dynamics.chemistry.tests.resolved_test import experiment

    _, process, columns = experiment(case)
    binding = process.bound.mechanism.bind_statistical(
        state, columns, {"gas:X": "inert"} if case == "uptake" else None
    )
    return StatisticalChemistry(binding, process.solver)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("case", ["gas", "uptake"])
def test_cpu_saturation_dependency(reverse, case, monkeypatch):
    """Reject stale saturation in either order and on legacy restart."""
    from particula.execution import statistical_coupling

    state, source, chemistry = _saturation_case()
    if case == "uptake":
        chemistry = _particle_reaction(state, case)
    sequence = source | chemistry if reverse else chemistry | source
    with pytest.raises(ValueError, match="thermodynamic refresh provider"):
        CPUSimulation(state, sequence, time_step=1e-4)

    with monkeypatch.context() as patch:
        patch.setattr(
            statistical_coupling, "_validate_saturation", lambda *args: None
        )
        legacy = CPUSimulation(state, sequence, time_step=1e-4).checkpoint()
    with pytest.raises(ValueError, match="thermodynamic refresh provider"):
        CPUSimulation.resume(legacy, sequence)


@pytest.mark.parametrize("gated", [False, True])
def test_cpu_independent_chemistry(gated):
    """Allow particle-only chemistry or a source with no saturation gate."""
    state, source, chemistry = _saturation_case()
    if gated:
        source.prescribed_saturation = True
        chemistry = _particle_reaction(state, "bulk")
    else:
        config = source.source_config
        domain = replace(config.strategy.validity_domain, saturation=None)
        source.source_config = replace(
            config, strategy=replace(config.strategy, validity_domain=domain)
        )
    owner = CPUSimulation(state, chemistry | source, time_step=1e-4)
    owner.step(1e-4)
    assert owner.completed_steps == 1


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
    source = runnable(state, config, prescribed_saturation=True)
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


def _split_growth():
    """Split one two-member point between equal parcels at fixed gas forcing."""
    from particula.dynamics.condensation.tests.statistical_condensation_test import (
        _make_case,
    )
    from particula.particles import StatisticalParticleData

    growth, state, resolved = _make_case(update=False, pairs=((2, 0),))
    source = resolved.particles
    source.masses = np.repeat(source.masses[:, :1], 2, axis=0)
    source.masses[1] = 0
    source.population = np.array([[2.0], [0.0]])
    source.charge = np.zeros((2, 1))
    source.volume = np.ones(2)
    state.gas.concentration = np.repeat(state.gas.concentration, 2, axis=0)
    state.environment.temperature = np.repeat(state.environment.temperature, 2)
    state.environment.pressure = np.repeat(state.environment.pressure, 2)
    state.environment.saturation_ratio = np.repeat(
        state.environment.saturation_ratio, 2, axis=0
    )
    state.particles = StatisticalParticleData.from_resolved(
        source, species=("organic",), water_index=1, capacity=4, attempts=0
    )
    StatisticalExchange(((0, 1, 0.3),)).apply(state.particles, 1.0)
    return growth, state


def test_growth_rejoins_shared_members():
    """A finite pair survives splitting, identical nonzero growth and reunion."""
    from particula.dynamics.coagulation.tests.statistical_coagulation_test import (
        _process,
    )

    growth, state = _split_growth()
    before = state.particles.species_mass_inventory.sum()
    owner = CPUSimulation(
        state,
        growth,
        time_step=1e-4,
        statistical_coupling=StatisticalCoupling(
            exchange=StatisticalExchange(((1, 0, 1e4),))
        ),
    )
    owner.step(1e-4)
    result = owner.snapshot()
    assert result.particles.species_mass_inventory.sum() != before
    np.testing.assert_allclose(_process().rate(result), [-1.0, 0.0], rtol=1e-13)
    assert len(result.particles.boxes[0].packet["edge_group"]) == 1


def test_repeated_growth_exchange_keeps_one_flank():
    """Bidirectional mixing keeps a single unchanged lineage per parcel."""
    growth, state = _split_growth()
    exchange = StatisticalExchange(((0, 1, 0.3), (1, 0, 0.3)))
    for _ in range(10):
        growth.execute(state, 1e-4)
        exchange.apply(state.particles, 1)
        for box in state.particles.boxes:
            assert len(box.packet["edge_group"]) == 1
            np.testing.assert_array_equal(box.packet["exchange_origin"], [0])


def test_particle_chemistry_preserves_exchange_origins():
    """Composition changes keep shared origins across the two parcels."""
    from particula.dynamics.chemistry.tests.statistical_test import (
        _get_mixed_bulk,
    )

    state, chemistry = _get_mixed_bulk()
    exchange = StatisticalExchange(((0, 1, 0.25), (1, 0, 0.25)))
    exchange.apply(state.particles, 1.0)
    original = [
        box.packet["exchange_origin"].copy() for box in state.particles.boxes
    ]
    chemistry.execute(state, 1e-8)
    assert np.all(state.particles.species_mass_inventory[:, 1] > 0)
    for box, origins in zip(state.particles.boxes, original, strict=True):
        np.testing.assert_array_equal(box.packet["exchange_origin"], origins)


@pytest.mark.parametrize("operator", ["source", "collision"])
def test_shared_survivors_and_independent_new_products(operator):
    """Two simultaneous products need unique IDs alongside their shared parent."""
    from particula.dynamics.coagulation.statistical_coagulation import (
        StatisticalCoagulationLayout,
    )
    from particula.dynamics.nucleation.statistical_source import (
        emit_statistical_particles,
    )

    _, state = _split_growth()
    particles = state.particles
    if operator == "source":
        emit_statistical_particles(particles, 0.75, [3e-18, 0.0], charge=1)
    else:
        layout = StatisticalCoagulationLayout.from_particles(particles)
        boxes = []
        for index in range(2):
            mass, count, charge, _ = layout.box_arrays(index)
            boxes.append(
                layout.restore_box(
                    index,
                    np.vstack((mass, 2 * mass)),
                    np.r_[count / 2, count / 4],
                    np.r_[charge, 2 * charge],
                    np.array([0, -1]),
                    elapsed=1.0,
                )
            )
        particles.boxes = tuple(boxes)
    StatisticalExchange(((1, 0, 1.0),)).apply(particles, 1.0)
    packet = particles.boxes[0].packet
    assert len(np.unique(packet["exchange_origin"])) == 3
    assert np.count_nonzero(packet["exchange_origin"] == 0) == 1


def test_retired_subgroup_does_not_renumber_survivor():
    """Removing a whole group must retain the next group's original identity."""
    from particula.dynamics.condensation.statistical_condensation import (
        StatisticalCondensationLayout,
    )
    from particula.dynamics.nucleation.statistical_source import (
        emit_statistical_particles,
    )

    _, state = _split_growth()
    emit_statistical_particles(state.particles, 0.75, [3e-18, 0.0], charge=1)
    layout, nodes = StatisticalCondensationLayout.from_particles(
        state.particles
    )
    nodes.population[:, 0] = 0
    nodes.masses[:, 0] = 0
    result = layout.restore(nodes, 1.0)
    for original, box in zip(state.particles.boxes, result.boxes, strict=True):
        np.testing.assert_array_equal(
            box.packet["exchange_origin"],
            original.packet["exchange_origin"][1:],
        )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_buffer_activation_retains_exchange_origins(device):
    """Resident activation preserves the original point and names the new one."""
    from particula.gpu.statistical_particles import (
        from_warp_statistical_particles,
        to_warp_statistical_particles,
    )

    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    _, state = _split_growth()
    # The receiving box already holds one incoming transfer in its buffer.
    particles = replace(state.particles, buffer_capacity=2)
    carrier = to_warp_statistical_particles(particles, device=device)
    for index in range(2):
        carrier.activate_buffer_slot(
            box=index,
            row_slot=1,
            subgroup_slot=1,
            row_id=77,
            role=1,
            weight=1.0,
            count=1.0,
            charge=0,
            diameter=1e-7,
            water=0.0,
            dry_species=np.array([2e-18]),
        )
    result = from_warp_statistical_particles(carrier)
    StatisticalExchange(((1, 0, 1.0),)).apply(result, 1.0)
    assert len(result.boxes[0].packet["exchange_origin"]) == 3


def test_row_projection_keeps_only_unmerged_origins():
    """Two independent sources merged by row need a fresh group identity."""
    from particula.dynamics.condensation.statistical_condensation import (
        StatisticalCondensationLayout,
    )
    from particula.dynamics.nucleation.statistical_source import (
        emit_statistical_particles,
    )

    _, state = _split_growth()
    emit_statistical_particles(state.particles, 0.75, [3e-18, 0.0], charge=1)
    StatisticalExchange(((1, 0, 1.0),)).apply(state.particles, 1.0)
    box = state.particles.boxes[0]
    original = box.packet["exchange_origin"].copy()
    # Put the two new identical subgroups in one row at unit multiplicity.
    from particula.particles._statistical.condensation_shape import (
        _get_shape_packet,
    )

    packet = box.packet
    rows = np.array([0, 0, 0])
    scale = box.weight[packet["row"][packet["edge_group"]]]
    box.packet = _get_shape_packet(
        packet["registry"],
        packet["rho"],
        rows,
        packet["charge"],
        packet["edge_group"],
        packet["node_mass"],
        packet["node_count"] * scale[:, None],
        packet["draws"],
        exchange_origin=original,
    )
    box.weight, box.role, box.row_ids = (
        np.ones(1),
        box.role[:1],
        box.row_ids[:1],
    )
    layout, nodes = StatisticalCondensationLayout.from_particles(
        state.particles, quadrature="row"
    )
    nodes.masses[0, :, 0] *= 1.1
    result = layout.restore(nodes, 1.0)
    origins = result.boxes[0].packet["exchange_origin"]
    assert len(origins) == 2
    assert origins[0] == original[0]
    assert origins[1] not in original
