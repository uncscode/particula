"""Independent fixed-step statistical condensation and transport checks."""

from dataclasses import replace

import numpy as np
import pytest
from particula import Aerosol
from particula.dynamics import (
    CondensationIsothermal,
    CondensationIsothermalStaggered,
    CondensationLatentHeat,
    MassCondensation,
)
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.gas import EnvironmentData, GasData
from particula.gas.vapor_pressure_strategies import (
    ConstantVaporPressureStrategy,
)
from particula.particles import (
    ParticleData,
    StatisticalParticleData,
    StatisticalParticleTransport,
)
from particula.particles.activity_strategies import ActivityIdealMolar
from particula.particles.statistical_archive import (
    load_statistical_particles,
    save_statistical_particles,
)
from particula.particles.surface_strategies import SurfaceStrategyVolume


def _make_case(
    kind=CondensationIsothermal,
    *,
    compressed=False,
    update=True,
    pairs=((2, 0), (1, 1)),
    water_index=1,
):
    """Create source and fit with independently accounted dry and water lanes."""
    generator = np.random.default_rng(9803)
    size = 96 if compressed else 5
    dry = generator.uniform(0.8, 1.2, size) * 1e-18
    water = generator.uniform(0.02, 0.2, size) * dry
    masses = np.column_stack((dry, water))
    if water_index == 0:
        masses = masses[:, ::-1]
    weights = np.full(size, 2e7) if compressed else np.arange(1, size + 1) * 1e7
    resolved = ParticleData(
        masses=masses[None].copy(),
        population=weights[None],
        charge=np.zeros((1, size)),
        density=np.array([1400.0, 1000.0])
        if water_index == 1
        else np.array([1000.0, 1400.0]),
        volume=np.array([0.4]),
        distribution_type="particle_resolved",
    )
    fit = StatisticalParticleData.from_resolved(
        resolved,
        species=("organic",),
        water_index=water_index,
        capacity=8,
        attempts=0,
    )
    gas = GasData(
        name=["inert", "water", "organic"],
        concentration=np.array([[1e-5, 5e-4, 4e-6]]),
        molar_mass=np.array([0.029, 0.018, 0.09]),
        partitioning=np.array([False, True, True]),
    )
    environment = EnvironmentData(
        temperature=np.array([298.0]),
        pressure=np.array([101325.0]),
        saturation_ratio=np.ones((1, 3)),
    )
    options = {}
    if kind is CondensationIsothermalStaggered:
        options = dict(theta_mode="half", num_batches=2, random_state=359)
    if kind is CondensationLatentHeat:
        options = dict(latent_heat=2.4e6)
    strategy = kind(
        molar_mass=gas.molar_mass.copy(),
        diffusion_coefficient=np.array([2e-5, 1.6e-5, 1.2e-5]),
        accommodation_coefficient=np.array([1.0, 0.8, 0.7]),
        activity_strategy=ActivityIdealMolar(
            np.array([0.09, 0.018])
            if water_index == 1
            else np.array([0.018, 0.09])
        ),
        surface_strategy=SurfaceStrategyVolume(
            density=1000.0, surface_tension=0.06
        ),
        vapor_pressure_strategy=ConstantVaporPressureStrategy(
            np.array([0.01, 1.0, 0.015])
        ),
        species_map=CondensationSpeciesMap(tuple(gas.name), pairs),
        update_gases=update,
        **options,
    )
    return (
        MassCondensation(strategy, statistical_water_index=water_index),
        Aerosol(particles=fit, gas=gas, environment=environment),
        Aerosol(
            particles=resolved, gas=gas.copy(), environment=environment.copy()
        ),
    )


def _wet_inventory(aerosol):
    """Return kg of dry material and liquid water per box in canonical order."""
    return np.column_stack(
        (
            aerosol.particles.species_mass_inventory,
            aerosol.particles.water_mass_inventory,
        )
    )


def test_shared_initial_box_evolves_independently_in_each_parcel():
    """Opposing organic forcing must conserve each parcel's own inventory."""
    process, source, _ = _make_case(pairs=((2, 0),))
    initial_box = source.particles.boxes[0]
    particles = replace(
        source.particles,
        boxes=(initial_box, initial_box),
        box_ids=(0, 1),
        volume=np.repeat(source.particles.volume, 2),
    )
    gas = replace(
        source.gas, concentration=np.repeat(source.gas.concentration, 2, axis=0)
    )
    gas.concentration[:, 2] = [4e-5, 0.0]
    batch = Aerosol(
        particles=particles,
        gas=gas,
        environment=EnvironmentData(
            temperature=np.repeat(source.environment.temperature, 2),
            pressure=np.repeat(source.environment.pressure, 2),
            saturation_ratio=np.repeat(
                source.environment.saturation_ratio, 2, axis=0
            ),
        ),
    )
    initial_dry_mass = particles.species_mass_inventory[:, 0].copy()
    initial_vapor = gas.concentration[:, 2].copy()
    duration = 2e-4
    process.execute(batch, duration, sub_steps=2)

    assert initial_box.clock == 0
    assert particles.boxes[0] is not particles.boxes[1]
    np.testing.assert_array_equal(
        [box.clock for box in particles.boxes], [duration, duration]
    )
    dry_mass_change = particles.species_mass_inventory[:, 0] - initial_dry_mass
    assert dry_mass_change[0] > 0 > dry_mass_change[1]
    np.testing.assert_allclose(
        dry_mass_change,
        (initial_vapor - gas.concentration[:, 2]) * particles.volume,
        rtol=1e-8,
        atol=0,
    )


@pytest.mark.parametrize(
    "kind",
    [
        CondensationIsothermal,
        CondensationIsothermalStaggered,
        CondensationLatentHeat,
    ],
)
@pytest.mark.parametrize("update", [True, False])
def test_exact_limit_uses_native_stage_order_and_energy(kind, update):
    """Compare each weighted singleton and gas lane against the resolved solver."""
    proc, stat, resolved = _make_case(
        kind, update=update, water_index=0, pairs=((2, 1), (1, 0))
    )
    control, _, _ = _make_case(
        kind, update=update, water_index=0, pairs=((2, 1), (1, 0))
    )
    before = _wet_inventory(stat)
    gas_before = stat.gas.concentration.copy()
    np.testing.assert_allclose(
        proc.rate(stat)[0, :5],
        control.rate(resolved)[0],
        rtol=2e-13,
        atol=1e-30,
    )
    proc.execute(stat, 2e-4, sub_steps=2)
    control.execute(resolved, 2e-4, sub_steps=2)
    np.testing.assert_allclose(
        _wet_inventory(stat),
        resolved.particles.species_mass_inventory[:, ::-1],
        rtol=2e-13,
        atol=0,
    )
    np.testing.assert_allclose(
        stat.gas.concentration, resolved.gas.concentration, rtol=3e-15
    )
    np.testing.assert_array_equal(
        stat.gas.concentration[:, 0], gas_before[:, 0]
    )
    change = _wet_inventory(stat) - before
    assert np.all(abs(change) > 1e-15)
    if update:
        np.testing.assert_allclose(
            (stat.gas.concentration - gas_before)[:, [2, 1]]
            * stat.particles.volume[:, None],
            -change,
            rtol=1e-8,
            atol=1e-21,
        )
    else:
        np.testing.assert_array_equal(stat.gas.concentration, gas_before)
    if kind is CondensationLatentHeat:
        assert np.all(abs(proc.last_latent_heat_energy) > 0)
        np.testing.assert_allclose(
            proc.last_latent_heat_energy,
            control.last_latent_heat_energy,
            rtol=1e-12,
        )


def test_shape_integrals_at_fit_and_poststep_restart(tmp_path):
    """Continuously integrate flanks before and after independent CPU restart."""
    process, aggregate, _ = _make_case(compressed=True)
    fit = aggregate.particles
    diameter = np.linspace(50e-9, 145e-9, 24)
    fraction = np.linspace(0, 1, 14)
    other = fit.copy()
    transport = StatisticalParticleTransport.from_populations(fit, other)
    transport.exchange(0, 0.25)
    transferred = transport.to_statistical_particles(1)
    before = transport.get_distributions(1, diameter, fraction)
    for key, value in transferred.get_distributions(
        0, diameter, fraction
    ).items():
        np.testing.assert_allclose(value, before[key], rtol=1e-12, atol=1e-24)
    aggregate.particles = transferred
    initial = transferred.boxes[0].packet["node_mass"].copy()
    process.execute(aggregate, 3e-4)
    current = aggregate.particles.boxes[0].packet
    assert not np.array_equal(initial, current["node_mass"])
    relative = (current["node_mass"][:, :, 0] - initial[:, :, 0]) / np.maximum(
        initial[:, :, 0], 1e-35
    )
    assert np.ptp(relative[initial[:, :, 0] > 0]) > 1e-5
    assert current["node_count"].sum() == pytest.approx(
        transport.get_inventory(1)["number"]
    )
    path = tmp_path / "step.npz"
    save_statistical_particles(path, aggregate.particles)
    restored = Aerosol(
        particles=load_statistical_particles(path),
        gas=aggregate.gas.copy(),
        environment=aggregate.environment.copy(),
    )
    for state in (aggregate, restored):
        process.execute(state, 1e-4)
    np.testing.assert_array_equal(
        restored.particles.boxes[0].packet["node_mass"],
        aggregate.particles.boxes[0].packet["node_mass"],
    )
    curves = restored.particles.get_distributions(0, [0, 1], [0, 1])
    np.testing.assert_allclose(
        curves["dry_mass"][-1],
        restored.particles.species_mass_inventory.sum(),
        rtol=2e-14,
    )
    np.testing.assert_allclose(
        curves["number"][-1], restored.particles.population.sum(), rtol=2e-14
    )
    assert restored.particles.boxes[0].clock == pytest.approx(0.0004)


@pytest.mark.parametrize("keep_water", [False, True])
def test_evaporation_retires_only_empty_members(keep_water):
    """Preserve water-only particles and return evaporated dry kg to the gas."""
    process, aggregate, resolved = _make_case(pairs=((2, 0),))
    if not keep_water:
        resolved.particles.masses[:, :, 1] = 0
        aggregate.particles = StatisticalParticleData.from_resolved(
            resolved.particles, species=("organic",), water_index=1
        )
    aggregate.gas.concentration[:] = 0
    process.condensation_strategy.vapor_pressure_strategy = (
        ConstantVaporPressureStrategy(np.array([1.0, 1.0, 1e7]))
    )
    initial = _wet_inventory(aggregate)[0]
    count = aggregate.particles.population.sum()
    process.execute(aggregate, 10.0)
    assert aggregate.particles.species_mass_inventory.sum() == 0
    assert aggregate.gas.concentration[0, 2] * aggregate.particles.volume[
        0
    ] == pytest.approx(initial[0], abs=0)
    assert aggregate.particles.water_mass_inventory[0] == pytest.approx(
        initial[1], abs=0
    )
    assert aggregate.particles.population.sum() == (count if keep_water else 0)
    assert aggregate.particles.get_distributions(0, [0.0, 1.0], [0.0, 1.0])[
        "number"
    ][0] == (count if keep_water else 0)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("latent", [False, True])
def test_prepared_fixed_four_continuation_and_forcing(device, latent):
    """Match the resolved four-stage contract, forcing changes and exact restart."""
    wp = pytest.importorskip("warp")
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    kind = CondensationLatentHeat if latent else CondensationIsothermal
    proc, stat, resolved = _make_case(kind, pairs=((1, 1),))
    control, _, _ = _make_case(kind, pairs=((1, 1),))
    dt = 2e-4
    with (
        proc.prepare(stat, device=device, time_step=dt) as driver,
        control.prepare(resolved, device=device, time_step=dt) as reference,
    ):
        driver.step()
        reference.step()
        first = driver.snapshot()
        host_proc, host_stat, _ = _make_case(kind, pairs=((1, 1),))
        host_proc.execute(host_stat, dt, sub_steps=4)
        np.testing.assert_allclose(
            _wet_inventory(first),
            _wet_inventory(host_stat),
            rtol=3e-8,
            atol=1e-23,
        )
        saved = driver.checkpoint()
        for session in (driver, reference):
            session.update_environment(temperature=np.array([287.0]))
            session.update_gas(np.array([[2e-5, 7e-4, 4e-6]]))
            session.step()
        ref = reference.snapshot()
        advanced = driver.snapshot()
        np.testing.assert_allclose(
            _wet_inventory(advanced),
            ref.particles.species_mass_inventory,
            rtol=2e-14,
            atol=0,
        )
        np.testing.assert_array_equal(
            advanced.gas.concentration, ref.gas.concentration
        )
        if latent:
            np.testing.assert_allclose(
                driver.diagnostics().latent_heat_energy,
                reference.diagnostics().latent_heat_energy,
                rtol=1e-14,
            )
    with proc.resume(saved, device=device) as resumed:
        resumed.update_environment(temperature=np.array([287.0]))
        resumed.update_gas(np.array([[2e-5, 7e-4, 4e-6]]))
        resumed.step()
        replay = resumed.snapshot()
    np.testing.assert_array_equal(
        replay.particles.boxes[0].packet["node_mass"],
        advanced.particles.boxes[0].packet["node_mass"],
    )
    assert replay.particles.boxes[0].clock == pytest.approx(2 * dt)


def test_prepared_rejects_unsupported_staggered_before_advancing():
    """Keep statistical and gas state unchanged on unsupported backend requests."""
    pytest.importorskip("warp")
    process, aggregate, _ = _make_case(CondensationIsothermalStaggered)
    before = _wet_inventory(aggregate)
    with pytest.raises(ValueError, match="equal-step"):
        process.prepare(aggregate, device="cpu", time_step=0.01)
    np.testing.assert_array_equal(_wet_inventory(aggregate), before)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_direct_shape_binding_matches_native_multivapor(device):
    """Advance independently masked gas lanes on both direct device carriers."""
    wp = pytest.importorskip("warp")
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    from particula.gpu.kernels.condensation import condensation_step_gpu
    from particula.gpu.kernels.tests.condensation_native_test import _state
    from particula.gpu.species_mapping import prepare_condensation_species_map
    from particula.gpu.statistical_condensation import (
        WarpStatisticalCondensation,
    )

    config = _state(device, scenario="disabled")
    reference = _state(device, scenario="disabled")
    particles = config.cpu_p
    particles.masses[particles.population == 0] = 0
    particles.density[-1] = 1000.0
    reference.p.density.assign(particles.density)
    reference.p.masses.assign(particles.masses)
    stat = StatisticalParticleData.from_resolved(
        particles, species=("one", "two"), water_index=2
    )
    shape = WarpStatisticalCondensation(stat, device=device)
    binding = prepare_condensation_species_map(
        shape.nodes,
        config.g,
        gas_names=config.cpu_g.name,
        species_map=CondensationSpeciesMap(
            tuple(config.cpu_g.name), config.pairs
        ),
    )
    options = dict(config.kwargs, species_binding=binding)
    del options["scratch_buffers"]
    result, _ = shape.step(config.g, **options)
    condensation_step_gpu(reference.p, reference.g, **reference.kwargs)
    assert result is shape
    restored = shape.to_cpu()
    expected = (
        reference.p.masses.numpy() * reference.p.population.numpy()[:, :, None]
    ).sum(1)
    np.testing.assert_allclose(
        np.column_stack(
            (restored.species_mass_inventory, restored.water_mass_inventory)
        ),
        expected,
        rtol=3e-13,
        atol=1e-29,
    )
    np.testing.assert_allclose(
        config.g.concentration.numpy(),
        reference.g.concentration.numpy(),
        rtol=3e-13,
        atol=1e-29,
    )
    np.testing.assert_allclose(
        config.energy.numpy(), reference.energy.numpy(), rtol=3e-13, atol=1e-23
    )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_exchanged_shapes_follow_each_parcels_forcing(device, tmp_path):
    """Opposite forcing yields independent, closed dry and gas inventories."""
    wp = pytest.importorskip("warp")
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    from particula.execution.checkpoint_io import (
        load_checkpoint,
        save_checkpoint,
    )

    process, donor, _ = _make_case(compressed=True, pairs=((2, 0),))
    _, receiver, _ = _make_case(compressed=True, pairs=((2, 0),))
    transport = StatisticalParticleTransport.from_populations(
        donor.particles, receiver.particles
    )
    transport.exchange(0, 0.25)
    for parcel, aggregate in enumerate((donor, receiver)):
        aggregate.particles = transport.to_statistical_particles(parcel)
        aggregate.gas.concentration[0, 2] = 4e-5 if parcel == 0 else 0.0
        initial = _wet_inventory(aggregate)
        control = Aerosol(
            particles=aggregate.particles.copy(),
            gas=aggregate.gas.copy(),
            environment=aggregate.environment.copy(),
        )
        duration = 1e-5
        process.execute(control, duration, sub_steps=4)
        with process.prepare(
            aggregate, device=device, time_step=duration
        ) as owner:
            owner.step()
            actual = owner.snapshot()
            np.testing.assert_array_equal(
                owner.diagnostics().active_slots,
                (actual.particles.population > 0).sum(1),
            )
            path = tmp_path / "exchange.pcr"
            save_checkpoint(owner.checkpoint(), path)
        saved = load_checkpoint(path)
        with process.resume(saved, device=device) as resumed:
            np.testing.assert_array_equal(
                _wet_inventory(actual), _wet_inventory(resumed.snapshot())
            )
        process.statistical_flank_intervals = 2
        with pytest.raises(ValueError, match="quadrature"):
            process.resume(saved, device=device)
        process.statistical_flank_intervals = 1
        difference = (_wet_inventory(actual) - initial)[0, 0]
        assert difference > 0 if parcel == 0 else difference < 0
        np.testing.assert_allclose(
            difference,
            (aggregate.gas.concentration[0, 2] - actual.gas.concentration[0, 2])
            * aggregate.particles.volume[0],
            rtol=1e-7,
            atol=1e-22,
        )
        np.testing.assert_allclose(
            _wet_inventory(actual),
            _wet_inventory(control),
            rtol=1e-9,
            atol=1e-25,
        )


@pytest.mark.parametrize("kind", ["bat", "kappa"])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_water_first_activity_matches_native_controls(kind, device):
    """Use the same water-first activities in resolved and statistical steps."""
    wp = pytest.importorskip("warp")
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    from particula.particles.activity_strategies import (
        ActivityBAT,
        ActivityKappaParameter,
    )

    process, aggregate, reference = _make_case(water_index=0, pairs=((1, 0),))
    activity = (
        ActivityBAT(0.2, 0.5, 1400.0)
        if kind == "bat"
        else ActivityKappaParameter(
            kappa=np.array([0.0, 0.4]),
            density=np.array([1000.0, 1400.0]),
            molar_mass=np.array([0.018, 0.09]),
            water_index=0,
        )
    )
    process.condensation_strategy.activity_strategy = activity
    with (
        process.prepare(
            aggregate, device=device, time_step=1e-5
        ) as statistical,
        process.prepare(reference, device=device, time_step=1e-5) as resolved,
    ):
        statistical.step()
        resolved.step()
        np.testing.assert_allclose(
            _wet_inventory(statistical.snapshot()),
            resolved.snapshot().particles.species_mass_inventory[:, ::-1],
            rtol=2e-14,
        )
    process.statistical_water_index = 1
    with pytest.raises(ValueError, match="disagrees with activity"):
        process.rate(aggregate)


def test_cpu_rejects_aliased_gas_before_changing_forcing():
    """Staging must preserve the native write-ownership boundary."""
    process, aggregate, _ = _make_case()
    aggregate.environment.saturation_ratio = aggregate.gas.concentration.view()
    before = aggregate.gas.concentration.copy()
    with pytest.raises(ValueError, match="must not alias"):
        process.execute(aggregate, 1e-4)
    np.testing.assert_array_equal(
        aggregate.environment.saturation_ratio, before
    )
    assert aggregate.particles.boxes[0].clock == 0


def test_ventilation_requires_stable_slots():
    """A fit may rebuild its quadrature nodes between steps."""
    from particula.execution.prepared_processes import statistical_capabilities

    process, state, _ = _make_case(CondensationLatentHeat)
    assert statistical_capabilities(process).resident
    process.condensation_strategy.heat_ventilation_factor = 2.0
    support = statistical_capabilities(process)
    assert not (support.resident or support.capture or support.checkpoint)
    with pytest.raises(NotImplementedError, match="ventilation"):
        process.rate(state)
    with pytest.raises(NotImplementedError, match="ventilation"):
        process.execute(state, time_step=1.0)
