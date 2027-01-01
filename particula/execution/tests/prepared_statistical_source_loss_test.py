"""Public statistical source and sink ownership, budgets and continuation."""

from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from particula.dynamics import Dilution, DilutionStrategy
from particula.dynamics.tests.native_nucleation_test import fixture, runnable
from particula.dynamics.tests.statistical_loss_test import (
    _shared_flanks,
    _two_row_limit,
)
from particula.execution.checkpoint_io import load_checkpoint, save_checkpoint
from particula.particles import StatisticalParticleData
from particula.particles.tests.statistical_particle_data_test import (
    _build_test_aerosol,
    _fit_test_population,
    _make_singleton_fixture,
)


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    """Exercise Warp CPU and hardware CUDA whenever available."""
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    return request.param


def _assert_continuation_equal(left, right):
    """Compare every source or sink state array and the evolving gas forcing."""
    assert left.completed_steps == right.completed_steps
    assert left.process == right.process
    np.testing.assert_array_equal(
        left.gas.concentration, right.gas.concentration
    )
    for (key, value), (key2, value2) in zip(
        left.state, right.state, strict=True
    ):
        assert key == key2
        np.testing.assert_array_equal(value, value2, err_msg=key)


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_shared_row_ordinary_step_keeps_counts_on_device(
    device, mode, monkeypatch
):
    """Ordinary shared counts and materials need no host packet preflight."""
    counts = np.array([[2.0, 4.0], [50.0, 50.0]])
    masses = np.full((2, 2, 2), 1e-12)
    aerosol = _shared_flanks(counts, masses, 8.0)
    process = Dilution(DilutionStrategy(0.001), algorithm_mode=mode)

    def unexpected_restore(*args):
        pytest.fail("ordinary loss step rebuilt the host packet")

    with process.prepare(aerosol, device=device, time_step=1.0) as owner:
        monkeypatch.setattr(
            "particula.gpu.statistical_loss._restore_loss_box",
            unexpected_restore,
        )
        owner.step()
        assert owner.completed_steps == 1


def _inventory_rejection_fixture(case):
    """Return the initial aerosol and its expected water inventory."""
    unit = np.nextafter(0.0, 1.0)
    if case in ("box_water", "box_dry"):
        # The input reader returns the largest float. After loss each
        # row represents 2**1023 kg, but the two rows together overflow.
        aerosol = _two_row_limit(case.removeprefix("box_"))
        initial_water = [np.finfo(float).max if case == "box_water" else 0.0]
        if case == "box_dry":
            assert (
                aerosol.particles.species_mass_inventory[0, 0]
                == np.finfo(float).max
            )
    elif case == "water_overflow":
        # Rounding the stored product before applying the source weight
        # gives a finite reader. The physical survivor kg still overflow.
        initial_water = [np.finfo(float).max]
        weight = float.fromhex("0x1.f246d46d6b38bp+0")
        members = float.fromhex("0x1.fce76a6c81f51p+512")
        water = float.fromhex("0x1.018eb3fca40f2p+511")
        counts = np.array([[0.0, members]])
        masses = np.array([[[0.0, 0.0], [1e-12, water]]])
        aerosol = _shared_flanks(counts, masses, weight)
    elif case == "trace_overflow":
        # Two quarter-ulp contributions round away in the input inventory.
        # Together they reach the overflow midpoint in the retirement sink.
        maximum = np.finfo(float).max
        initial_water = [maximum]
        n = 2.0**512
        counts = np.array([[0.0, n]] * 3 + [[0.0, 1.0]])
        masses = np.zeros((4, 2, 2))
        masses[:, 1, 0] = 1e-12
        masses[:, 1, 1] = [maximum / n, 2.0**969 / n, 2.0**969 / n, unit]
        aerosol = _shared_flanks(counts, masses, 1.0)
    elif case == "overflow":
        # The stored inventory and the tiny removed fraction fit fp64.
        # The physical survivor mass exceeds the float64 limit.
        initial_water = [0.0]
        counts = np.array([[0.0, 1e90]] * 8)
        masses = np.zeros((8, 2, 2))
        masses[:, 1, 0] = 8e231
        aerosol = _shared_flanks(
            counts, masses, 2.0**302, edges=np.zeros(8, dtype=int)
        )
    elif case == "moment":
        # Eight large flanks share a subgroup. Their combined moment
        # requires a larger weight than any individual count suggests.
        initial_water = [6 * np.finfo(float).tiny]
        counts = np.array([[0.0, 2.0]] * 8 + [[0.0, 1.5]])
        masses = np.zeros((9, 2, 2))
        masses[:8, 1, 0] = 8e231
        masses[8, 1] = [1e-12, 4 * np.finfo(float).tiny]
        aerosol = _shared_flanks(
            counts, masses, 32.0, edges=np.array([0] * 8 + [1])
        )
    else:
        initial_water = [8 * unit]
        counts = np.array([[0.0, 2.0], [0.0, 1.3e302]])
        masses = np.zeros((2, 2, 3))
        masses[0, 1] = [1e-12, 0.0, 4 * unit]
        masses[1, 1, 1] = 1e6
        aerosol = _shared_flanks(counts, masses, 8.0)
    return aerosol, initial_water


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize(
    "depth,accepted,case",
    [
        (-np.log(0.625), 0, "water"),
        (-np.log(0.96), 1, "water"),
        (0.01, 0, "moment"),
        (1e-15, 0, "overflow"),
        (1600.0, 0, "trace_overflow"),
        (1e-16, 0, "water_overflow"),
        (1e-16, 0, "box_water"),
        (1e-16, 0, "box_dry"),
    ],
)
def test_shared_row_inventory_rejection_precedes_publication(
    device, mode, depth, accepted, case
):
    """Incompatible water and diameter scales leave the last step resumable."""
    aerosol, initial_water = _inventory_rejection_fixture(case)
    np.testing.assert_array_equal(
        aerosol.particles.water_mass_inventory, initial_water
    )
    aerosol.particles.boxes[0].rng[1] = 17
    aerosol.gas.concentration[:] = 0.02
    process = Dilution(DilutionStrategy(depth), algorithm_mode=mode)
    if case != "water":
        boxes = aerosol.particles.boxes
        gas = aerosol.gas.concentration.copy()
        with pytest.raises(ValueError, match="inventory"):
            process.execute(aerosol, 1.0)
        assert aerosol.particles.boxes is boxes
        np.testing.assert_array_equal(aerosol.gas.concentration, gas)
        assert process.last_statistical_sink is None
    with process.prepare(aerosol, device=device, time_step=1.0) as owner:
        if accepted:
            owner.step()
        before = owner.checkpoint()
        ledger = owner.process_diagnostics()
        with pytest.raises(ValueError, match="inventory"):
            owner.step()
        assert owner.completed_steps == accepted
        assert owner.current_time == accepted
        if ledger is None:
            assert owner.process_diagnostics() is None
        else:
            for name, value in ledger.items():
                np.testing.assert_array_equal(
                    owner.process_diagnostics()[name], value
                )
        after = owner.checkpoint()
        _assert_continuation_equal(before, after)
        snapshot = owner.snapshot()
        assert snapshot.particles.boxes[0].rng[1] == 17
        np.testing.assert_array_equal(
            snapshot.particles.water_mass_inventory, initial_water
        )
        np.testing.assert_array_equal(
            snapshot.gas.concentration, before.gas.concentration
        )
    with process.resume(after, device=device) as resumed:
        _assert_continuation_equal(before, resumed.checkpoint())
        np.testing.assert_array_equal(
            resumed.snapshot().particles.population,
            snapshot.particles.population,
        )


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_shared_row_binomial_trace_retirement_after_resume(device, mode):
    """Charge the last member only, even with the initial weight on device."""
    unit = np.nextafter(0.0, 1.0)
    counts = np.array([[0.75, 1.25]]) * 1.5
    masses = np.array([[[1e-12, 0.0, 0.0], [1e-12, unit, unit]]])
    aerosol = _shared_flanks(counts, masses, 1.5)
    process = Dilution(
        DilutionStrategy(np.log(2.0)),
        statistical_survival="binomial",
        algorithm_mode=mode,
    )
    with process.prepare(
        aerosol, device=device, time_step=1.0, root_seed=0
    ) as owner:
        owner.step()
        partial = owner.snapshot().particles
        assert partial.population.sum() == 1.0
        assert partial.boxes[0].rng[1] == 3
        assert owner.process_diagnostics()["water_mass"][0] == unit
        assert owner.process_diagnostics()["dry_species_mass"][0, 1] == unit
        saved = owner.checkpoint()
        owner.step()
        with process.resume(saved, device=device) as resumed:
            resumed.step()
            _assert_continuation_equal(owner.checkpoint(), resumed.checkpoint())
            retired = resumed.snapshot().particles
            assert retired.population.sum() == 0.0
            assert retired.boxes[0].rng[1] == 4
            sink = resumed.process_diagnostics()
            assert sink["number"][0] == 1.0
            assert sink["water_mass"][0] == unit
            assert sink["dry_species_mass"][0, 1] == unit


@pytest.mark.parametrize("mode", ["binomial", "expected"])
def test_dilution_replay_and_absolute_sink_budget(device, tmp_path, mode):
    """Dilution must account for flushed gas and reproduce each subsequent draw."""
    resolved = _make_singleton_fixture()
    resolved.population[0, :2] = [144, 192]
    aerosol = _build_test_aerosol(_fit_test_population(resolved, capacity=4))
    aerosol.gas.concentration[:] = [[2e-6], [5e-6]]
    process = Dilution(DilutionStrategy(0.125), statistical_survival=mode)
    before = aerosol.particles
    with process.prepare(
        aerosol, device=device, time_step=2, time=18, root_seed=82
    ) as owner:
        assert owner.process_diagnostics() is None
        owner.step()
        snapshot = owner.snapshot()
        sink = owner.process_diagnostics()
        np.testing.assert_allclose(
            snapshot.particles.population.sum(axis=1) + sink["number"],
            before.population.sum(axis=1),
        )
        np.testing.assert_allclose(
            snapshot.particles.species_mass_inventory
            + sink["dry_species_mass"],
            before.species_mass_inventory,
            rtol=2e-13,
            atol=0,
        )
        np.testing.assert_allclose(
            snapshot.gas.concentration,
            aerosol.gas.concentration * np.exp(-0.25),
            atol=0,
        )
        np.testing.assert_allclose(
            snapshot.gas.concentration * before.volume[:, None]
            + sink["gas_mass"],
            aerosol.gas.concentration * before.volume[:, None],
            atol=0,
        )
        sink["number"][:] = -1
        assert np.all(owner.process_diagnostics()["number"] >= 0)
        path = tmp_path / "source-loss.npz"
        owner.update_gas([4e-6])
        owner.update_environment(temperature=296)
        save_checkpoint(owner.checkpoint(), path)
        saved = load_checkpoint(path)
        with process.resume(saved, device=device) as copy:
            assert copy.process_diagnostics() is None
            assert copy.current_time == 20
            copy.run(2)
            owner.run(2)
            _assert_continuation_equal(owner.checkpoint(), copy.checkpoint())
        with pytest.raises(ValueError, match="clock"):
            process.resume(replace(saved, completed_steps=10))
        with pytest.raises(ValueError, match="original"):
            Dilution(DilutionStrategy(0.25), statistical_survival=mode).resume(
                saved
            )


def test_start_empty_source_charge_pulse_and_exact_restart(device, tmp_path):
    """Mapped gas consumption and external injection use separate mass budgets."""
    aerosol, config = fixture(capacity=8)
    process = runnable(aerosol, config, prescribed_saturation=True)
    resolved = aerosol.particles
    resolved.population[:] = 0
    resolved.masses[:] = 0
    aerosol.particles = StatisticalParticleData.from_resolved(
        resolved,
        species=("A", "B", "inert"),
        capacity=8,
        buffer_capacity=4,
    )
    with process.prepare(aerosol, device=device, time_step=1) as owner:
        emitted = np.array([[1e-21, 3e-22, 0.0, 0.0]])
        owner.emit([1.5], emitted, charge=-2, maximum_slot_weight=2)
        assert owner.completed_steps == 0
        pulse = owner.snapshot()
        np.testing.assert_array_equal(
            pulse.gas.concentration, aerosol.gas.concentration
        )
        np.testing.assert_allclose(pulse.particles.charge_inventory, [-3])
        owner.step()
        born = owner.snapshot()
        assert born.particles.population.sum() > 1.5
        gas_consumed = (
            pulse.gas.concentration - born.gas.concentration
        ) * resolved.volume[:, None]
        for gas_index, particle_index in config.species_map.gas_to_particle:
            np.testing.assert_allclose(
                born.particles.species_mass_inventory[:, particle_index]
                - pulse.particles.species_mass_inventory[:, particle_index],
                gas_consumed[:, gas_index],
                rtol=2e-12,
                atol=1e-30,
            )
        path = tmp_path / "birth.npz"
        save_checkpoint(owner.checkpoint(), path)
        with process.resume(load_checkpoint(path)) as resumed:
            assert resumed.process_diagnostics() is None
            resumed.step()
            owner.step()
            _assert_continuation_equal(owner.checkpoint(), resumed.checkpoint())


def test_birth_growth_collision_handoff(device):
    """A source point can grow, collide and retain its mapped material budgets."""
    from particula.dynamics import (
        ActivationNucleationStrategy,
        BrownianCoagulationStrategy,
        Coagulation,
        Nucleation,
        NucleationSourceConfig,
    )
    from particula.dynamics.condensation.tests.statistical_condensation_test import (
        _make_case,
        _wet_inventory,
    )
    from particula.dynamics.nucleation.nucleation_strategies import (
        InjectionComposition,
    )
    from particula.dynamics.nucleation.species_mapping import (
        NucleationSpeciesMap,
    )

    growth, aerosol, resolved = _make_case(pairs=((2, 0),))
    sample, config = fixture()
    source = runnable(sample, config)
    resolved.particles.volume[:] = 1e-12
    resolved.particles.population[:] = [[12, 20, 10, 8, 6]]
    aerosol.particles = StatisticalParticleData.from_resolved(
        resolved.particles,
        species=("organic",),
        water_index=1,
        capacity=8,
        buffer_capacity=8,
    )
    strategy = source.source_config.strategy
    assert isinstance(strategy, ActivationNucleationStrategy)
    # Use a stable seed under this vapor forcing so growth retains its charge.
    strategy = replace(
        strategy,
        coefficient=1e-6,
        injection_composition=InjectionComposition((0, 0, 30000)),
    )
    source = Nucleation(
        NucleationSourceConfig(
            strategy,
            2,
            NucleationSpeciesMap(tuple(aerosol.gas.name), ((2, 0),)),
        ),
        source.commit_config,
        prescribed_saturation=True,
    )

    def material(state):
        """Sum particle and mapped gas mass [kg] for each material."""
        return (
            _wet_inventory(state)
            + state.gas.concentration[:, [2, 1]]
            * state.particles.volume[:, None]
        )

    initial = material(aerosol)
    with source.prepare(aerosol, device=device, time_step=1) as owner:
        owner.step()
        born = owner.snapshot()
    assert born.particles.population.sum() > aerosol.particles.population.sum()
    with growth.prepare(born, device=device, time_step=1e-4) as owner:
        owner.step()
        grown = owner.snapshot()
    assert np.any(_wet_inventory(grown) != _wet_inventory(born))
    np.testing.assert_allclose(
        grown.particles.charge_inventory,
        born.particles.charge_inventory,
        atol=1e-12,
    )
    np.testing.assert_allclose(material(grown), initial, rtol=2e-12, atol=0)
    collision = Coagulation(BrownianCoagulationStrategy("particle_resolved"))
    with collision.prepare(
        grown, device=device, time_step=2.0, root_seed=9
    ) as owner:
        owner.step()
        final = owner.snapshot()
        assert owner.coagulation_diagnostics()["events"][0] > 0
    assert final.particles.population.sum() < grown.particles.population.sum()
    np.testing.assert_allclose(material(final), initial, rtol=2e-12, atol=0)
    np.testing.assert_allclose(
        final.particles.charge_inventory,
        born.particles.charge_inventory,
        atol=1e-12,
    )


def test_prepared_charged_wall_rejects_changed_field_on_resume(device):
    """Changing the signed field changes the wall law used after restart."""
    from copy import deepcopy

    from particula.dynamics import WallLoss
    from particula.dynamics.tests.statistical_loss_test import _wall_strategies

    strategy = next(
        item
        for item in _wall_strategies()
        if getattr(item, "chamber_geometry", None) == "rectangular"
        and hasattr(item, "wall_electric_field")
    )
    strategy = deepcopy(strategy)
    strategy.wall_electric_field = -125.0
    wall = WallLoss(strategy)
    aerosol = _build_test_aerosol(
        _fit_test_population(_make_singleton_fixture(), capacity=4)
    )
    with wall.prepare(aerosol, device=device, time_step=300) as owner:
        owner.step()
        assert owner.process_diagnostics()["number"][0] > 0
        assert not owner.process_diagnostics()["gas_mass"].any()
        saved = owner.checkpoint()
        with wall.resume(saved) as restored:
            owner.step()
            restored.step()
            _assert_continuation_equal(
                owner.checkpoint(), restored.checkpoint()
            )
        changed = deepcopy(strategy)
        changed.wall_electric_field = (-125.0, 0.0, 0.0)
        with pytest.raises(ValueError, match="original"):
            WallLoss(changed).resume(saved)


@pytest.mark.parametrize(
    "geometry",
    ["coupled_spherical", "coupled_cylindrical", "coupled_rectangular"],
)
def test_prepared_coupled_statistical_wall_restart(device, geometry):
    """Preserve wet survival, signed charge and field across restart."""
    from copy import deepcopy

    from particula.dynamics import WallLoss
    from particula.execution.tests.prepared_restart_capture_test import scenario

    _, wall, duration = scenario(geometry)
    aerosol = _build_test_aerosol(
        _fit_test_population(_make_singleton_fixture(), capacity=4)
    )
    reference = deepcopy(aerosol)
    wall.execute(reference, duration)
    with wall.prepare(aerosol, device=device, time_step=duration) as owner:
        owner.step()
        for name, loss in wall.last_statistical_sink.items():
            np.testing.assert_allclose(
                owner.process_diagnostics()[name], loss, rtol=2e-11, atol=0
            )
        checkpoint = owner.checkpoint()
        with wall.resume(checkpoint) as resumed:
            owner.step()
            resumed.step()
            _assert_continuation_equal(owner.checkpoint(), resumed.checkpoint())
        for key, value in [
            ("field_axis", "x"),
            ("wall_electric_field", 25000.0),
        ]:
            changed = deepcopy(wall.wall_loss_strategy)
            setattr(changed, key, value)
            with pytest.raises(ValueError, match="original"):
                WallLoss(changed).resume(checkpoint)
