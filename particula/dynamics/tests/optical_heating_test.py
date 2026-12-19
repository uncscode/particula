"""A warm illuminated solution sphere conserves water and energy."""

import numpy as np
import numpy.testing as npt
import pytest
from particula import Aerosol
from particula.dynamics.optical_heating import (
    HeatingPhysics,
    OpticalHeating,
    heating_step,
)
from particula.execution.cpu_simulation import CPUSimulation
from particula.gas import EnvironmentData, GasData
from particula.gas.vapor_pressure_strategies import WaterBuckStrategy
from particula.optics import OpticalConfig, get_mie_efficiencies
from particula.particles import ParticleData
from particula.util.constants import GAS_CONSTANT
from scipy.constants import Stefan_Boltzmann
from scipy.optimize import brentq

TEMPERATURE = 298.15
MOLAR_WATER = 0.01801528
DT = 5e-5


def illuminated_state(*, irradiance=9e4, gas_offset=0):
    """Return one illuminated resolved box with an inert gas and an empty slot."""
    model = HeatingPhysics(radiation_temperature=TEMPERATURE)
    radius = np.array([4e-6, 6e-6, 0.0])
    wet = (4 * np.pi / 3) * radius**3
    mass = wet[:, None] * np.array([0.72 * 997, 0.28 * 1600])
    particles = ParticleData(
        masses=mass[None, :, :],
        population=np.array([[24.0, 40.0, 0.0]]),
        charge=np.zeros((1, 3)),
        density=np.array([997.0, 1600.0]),
        volume=np.array([0.04]),
        distribution_type="particle_resolved",
    )
    vapor = (
        0.72
        / (0.72 + model.kappa * 0.28)
        * WaterBuckStrategy().pure_vapor_pressure(TEMPERATURE)
        * MOLAR_WATER
        / (GAS_CONSTANT * TEMPERATURE)
    )
    gas = GasData(
        name=["inert", "water"],
        molar_mass=np.array([0.05, MOLAR_WATER]),
        concentration=np.array([[4e-7, vapor + gas_offset]]),
        partitioning=np.array([False, True]),
    )
    state = Aerosol(
        particles=particles,
        gas=gas,
        environment=EnvironmentData(
            temperature=np.array([TEMPERATURE]),
            pressure=np.array([101325.0]),
            saturation_ratio=np.zeros((1, 2)),
        ),
    )
    light = OpticalHeating(
        OpticalConfig([550e-9], particle_index=1.5 + 0.08j),
        [irradiance],
        gas_water="water",
        physics=model,
    )
    light.attach_fields(state)
    return state, light


def test_discrete_heating_rejects_before_registering_fields():
    """Reject storage that cannot hold per-slot temperature and power."""
    resolved, process = illuminated_state()
    particles = ParticleData(
        masses=resolved.particles.masses,
        population=resolved.particles.slot_concentration_density,
        charge=resolved.particles.charge,
        density=resolved.particles.density,
        volume=np.ones(1),
        distribution_type="discrete",
    )
    aerosol = Aerosol(
        particles=particles, gas=resolved.gas, environment=resolved.environment
    )
    with pytest.raises(ValueError, match="requires particle_resolved storage"):
        process.attach_fields(aerosol)
    with pytest.raises(ValueError, match="requires particle_resolved storage"):
        process.validate(aerosol)
    assert not aerosol.fields.specs


def test_energy_water_and_temperature_match_independent_roots():
    """Compare a directly calculated first-step energy and mass ledger."""
    aerosol, process = illuminated_state()
    start = aerosol.particles.masses.copy()
    initial_water = aerosol.gas.concentration[0, 1]
    weights = aerosol.particles.population[0, :2] / 0.04
    radius = aerosol.particles.radii[0, :2]
    q = get_mie_efficiencies(radius, 550e-9, 1.5 + 0.08j)
    power = 9e4 * q.absorption * np.pi * radius**2
    expected_loss, expected_temp = [], []
    p = process.physics
    for i, r in enumerate(radius):
        water, solute = start[0, i]
        aw = 0.72 / (0.72 + p.kappa * 0.28)

        def loss(t, r=r, water=water, aw=aw):
            c = t - 273.15
            buck = 611.21 * np.exp((18.678 - c / 234.5) * c / (257.14 + c))
            saturated = aw * buck * MOLAR_WATER / (GAS_CONSTANT * t)
            return min(
                water,
                4
                * np.pi
                * r
                * p.diffusivity
                * DT
                * max(saturated - initial_water, 0),
            )

        def balance(
            t, r=r, water=water, solute=solute, absorbed=power[i], loss=loss
        ):
            area = 4 * np.pi * r**2
            return (
                (t - TEMPERATURE)
                * (
                    p.water_heat_capacity * water
                    + p.solute_heat_capacity * solute
                    + DT * p.conductivity * area / r
                )
                + DT
                * p.emissivity
                * Stefan_Boltzmann
                * area
                * (t**4 - TEMPERATURE**4)
                + p.latent_heat * loss(t)
                - DT * absorbed
            )

        root = brentq(balance, TEMPERATURE, TEMPERATURE + 3, xtol=1e-12)
        expected_temp.append(root)
        expected_loss.append(loss(root))
    owner = CPUSimulation(aerosol, process, time_step=DT)
    owner.step(DT)
    state = owner.snapshot()
    temp = state.fields[process.temperature_field][0]
    npt.assert_allclose(temp[:2], expected_temp, rtol=2e-14)
    npt.assert_allclose(
        start[0, :2, 0] - state.particles.masses[0, :2, 0],
        expected_loss,
        rtol=1e-10,
    )
    npt.assert_array_equal(state.particles.masses[..., 1], start[..., 1])
    npt.assert_allclose(
        state.gas.concentration[0, 1] - initial_water,
        weights @ np.array(expected_loss),
        atol=5e-18,
    )
    npt.assert_array_equal(state.gas.concentration[0, 0], 4e-7)
    npt.assert_array_equal(state.fields[process.power_field][0, 2], 0.0)
    energy = np.array([state.fields[key][0] for key in process.energy_fields])
    npt.assert_allclose(energy[0], weights @ power * DT, rtol=1e-13)
    npt.assert_allclose(energy[0], energy[1:].sum(), rtol=1e-10)

    # Resolve the named J/m³ channels. A permutation preserves the sum.
    temperature = np.array(expected_temp)
    area = 4 * np.pi * radius**2
    capacity = (
        start[0, :2, 0] * p.water_heat_capacity
        + start[0, :2, 1] * p.solute_heat_capacity
    )
    channels = {
        "conduction": DT
        * p.conductivity
        * area
        / radius
        * (temperature - TEMPERATURE),
        "radiation": DT
        * p.emissivity
        * Stefan_Boltzmann
        * area
        * (temperature**4 - TEMPERATURE**4),
        "latent": p.latent_heat * np.array(expected_loss),
        "sensible": capacity * (temperature - TEMPERATURE),
    }
    for name, values in channels.items():
        npt.assert_allclose(
            state.fields[f"optical_heating.{name}_energy"][0],
            weights @ values,
            rtol=1e-10,
            atol=0,
            err_msg=name,
        )


def test_dark_control_and_failed_temperature_step():
    """A dark equilibrium stays at rest and an invalid solve changes no state."""
    dark, process = illuminated_state(irradiance=0)
    initial = dark.particles.masses.copy()
    process.execute(dark, DT)
    npt.assert_allclose(dark.particles.masses, initial, rtol=3e-15)

    hot, process = illuminated_state(irradiance=1e12)
    initial = hot.particles.masses.copy()
    with pytest.raises(ValueError, match="temperature left"):
        process.execute(hot, DT)
    npt.assert_array_equal(hot.particles.masses, initial)
    npt.assert_array_equal(hot.fields[process.temperature_field], 0)


@pytest.fixture(params=["cpu", "cuda:0"])
def resident_device(request):
    """Run resident kernels on each available device."""
    import warp as wp

    if request.param == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return request.param


def _register_heating(capacity=512):
    from particula import ProcessRegistry
    from particula.dynamics.optical_heating_gpu import OpticalHeatingAdapter

    registry = ProcessRegistry()
    registry.register(
        OpticalHeating, OpticalHeatingAdapter(coefficient_capacity=capacity)
    )
    return registry


def test_resident_optics_follow_mass_and_temperature(resident_device, tmp_path):
    """Recompute optical feedback on device and record post-step state."""
    from particula.execution.optical_recording import (
        OpticalHistory,
        OpticalObserver,
        read_optical_history,
    )
    from particula.execution.prepared_recording import run_prepared
    from particula.optics import population_optics

    initial, process = illuminated_state()
    config = OpticalConfig(
        [450e-9, 550e-9, 700e-9],
        species_index=[(1.33, 1.73 + 0.03j)] * 3,
    )
    process = OpticalHeating(
        config,
        [3e4, 4e4, 2e4],
        gas_water="water",
        physics=process.physics,
    )
    reference = CPUSimulation(initial, process, time_step=DT)
    count = 12
    reference.step(DT)
    first_power = reference.snapshot().fields[process.power_field]
    for step in range(2, count + 1):
        reference.step(step * DT)
    expected = reference.snapshot()
    path = tmp_path / "heating.sqlite"
    registry = _register_heating()
    with process.prepare(
        initial,
        device=resident_device,
        time_step=DT,
        process_registry=registry,
    ) as owner:
        history = OpticalHistory(
            path, config, variables=("absorption",), water_vapor="water"
        )
        observer = OpticalObserver(
            owner, history, batch_size=3, coefficient_capacity=512
        )
        run_prepared(owner, count * DT, optics=observer, optical_initial=True)
        actual = owner.snapshot()
        checkpoint = owner.checkpoint()
        owner.run(2)
        continued = owner.snapshot()
        with process.resume(checkpoint, process_registry=registry) as resumed:
            resumed.run(2)
            npt.assert_array_equal(
                resumed.snapshot().particles.masses,
                continued.particles.masses,
            )
    assert not np.array_equal(actual.fields[process.power_field], first_power)
    npt.assert_allclose(
        actual.particles.masses, expected.particles.masses, rtol=6e-12
    )
    npt.assert_allclose(
        actual.gas.concentration, expected.gas.concentration, rtol=2e-14
    )
    for name, array in expected.fields.items():
        npt.assert_allclose(actual.fields[name], array, rtol=2e-9, atol=1e-21)
    metadata, observations = list(read_optical_history(path))[-1]
    assert metadata["relative_humidity"]["gas_species"] == "water"
    assert metadata["relative_humidity"]["axes"] == ["time", "box"]
    humidity = WaterBuckStrategy().saturation_ratio(
        expected.gas.concentration[:, 1],
        MOLAR_WATER,
        expected.environment.temperature,
    )
    npt.assert_allclose(
        observations["relative_humidity"][-1], humidity, rtol=2e-14
    )
    npt.assert_allclose(
        observations["absorption"][-1],
        population_optics(actual.particles, config).absorption,
        rtol=2e-10,
    )


@pytest.mark.parametrize(
    ("capacity", "irradiance", "status"), [(1, 9e4, 102), (512, 1e12, 103)]
)
def test_resident_failed_batch_does_not_publish(
    resident_device,
    capacity,
    irradiance,
    status,
):
    """Reject invalid optics or an unbracketed root before touching state."""
    initial, process = illuminated_state(irradiance=irradiance)
    with process.prepare(
        initial,
        device=resident_device,
        time_step=DT,
        process_registry=_register_heating(capacity),
    ) as owner:
        owner.step()
        with pytest.raises(ValueError, match=f"failure {status}"):
            owner.synchronize()
        with owner._scope():
            npt.assert_array_equal(
                owner._session.particles.masses.numpy(),
                initial.particles.masses,
            )
            npt.assert_array_equal(
                owner._session.gas.concentration.numpy(),
                initial.gas.concentration,
            )
            for name, buffer in owner._extension_fields.arrays.items():
                npt.assert_array_equal(buffer.numpy(), initial.fields[name])


def test_passive_grey_emissivity_bounds():
    """A passive grey surface emits at most as much as a blackbody.

    OpenStax (2016), University Physics Vol. 2, §1.6, defines the
    dimensionless emissivity on [0, 1]. The endpoints and out-of-range
    inputs are synthetic.
    https://openstax.org/books/university-physics-volume-2/pages/1-6-mechanisms-of-heat-transfer
    """
    assert HeatingPhysics(emissivity=0.0).emissivity == 0.0
    assert HeatingPhysics(emissivity=1.0).emissivity == 1.0
    for inadmissible in (-0.01, 1.01):
        with pytest.raises(ValueError, match="Invalid optical heating"):
            HeatingPhysics(emissivity=inadmissible)


def test_radiation_warms_dry_spheres_below_the_radiative_bath():
    """Verify signed net radiation against a manufactured warm-bath root.

    OpenStax (2016), University Physics Vol. 2, Eq. 1.10, gives net
    grey-body exchange. CODATA 2022 gives the radiation constant below.
    The synthetic continuum spheres have no liquid
    water. Balance sensible warming with inward radiation when the gas
    matches the final particle temperature and the light is off.
    https://openstax.org/books/university-physics-volume-2/pages/1-6-mechanisms-of-heat-transfer
    https://physics.nist.gov/cgi-bin/cuu/Value?sigma
    """
    radii = np.array([4e-6, 8e-6])
    target = 300.0
    bath = 325.0
    step = 1e-3
    emissivity = 0.75
    # CODATA 2022 sigma in W m^-2 K^-4, rounded to ten significant digits.
    sigma = 5.670374419e-8
    radiated = (
        step * 4 * np.pi * radii**2 * emissivity * sigma * (target**4 - bath**4)
    )
    solute = (4 / 3) * np.pi * radii**3 * 1600
    heat_capacity = solute * 1500
    new, loss, ledger = heating_step(
        radii,
        np.zeros(2),
        solute,
        np.zeros(2),
        np.zeros(2),
        target + radiated / heat_capacity,
        target,
        0.0,
        MOLAR_WATER,
        step,
        HeatingPhysics(emissivity=emissivity, radiation_temperature=bath),
    )
    npt.assert_allclose(new, target, rtol=0, atol=2e-10)
    npt.assert_array_equal(loss, 0)
    npt.assert_allclose(ledger[2], radiated, rtol=3e-10, atol=0)
    npt.assert_allclose(ledger[4], -radiated, rtol=3e-10, atol=0)


def test_optical_heating_is_invariant_to_represented_volume():
    """Replicating the same synthetic suspension leaves intensive budgets fixed.

    At fixed radius and composition the extensive transfer is the sum of
    each per-particle transfer times its represented count. Replicating
    count and volume by the same factor leaves the transfer per m³ fixed.
    """
    reference, heating = illuminated_state()
    replica, replica_heating = illuminated_state()
    replica.particles.population[:] *= 3
    replica.particles.volume[:] *= 3
    initial_gas = reference.gas.concentration.copy()
    for state, process in ((reference, heating), (replica, replica_heating)):
        process.advance(state, time=0.0, time_step=DT, context=None)
    assert reference.gas.concentration[0, 1] > initial_gas[0, 1]
    assert reference.fields[heating.energy_fields[0]][0] > 0
    npt.assert_allclose(
        replica.gas.concentration - initial_gas,
        reference.gas.concentration - initial_gas,
        rtol=3e-13,
        atol=0,
    )
    for field in heating.energy_fields:
        npt.assert_allclose(
            replica.fields[field], reference.fields[field], rtol=3e-13, atol=0
        )


def test_heating_keeps_box_ledgers_separate_and_rejects_bad_temperature():
    """A supersaturated second box absorbs light without releasing water."""
    from particula import _cpu_batch
    from particula.dynamics.tests.multibox_runnable_test import batch

    single, process = illuminated_state()
    expanded = batch(single)
    # Register fresh fields with the two-box dimensions.
    aerosol = Aerosol(
        particles=expanded.particles,
        gas=expanded.gas,
        environment=expanded.environment,
    )
    process.attach_fields(aerosol)
    aerosol.gas.concentration[1, 1] = 0.1
    aerosol.environment.temperature[1] = 500.0
    originals = _cpu_batch.arrays(aerosol)
    before = {k: a.copy() for k, a in originals.items()}
    with pytest.raises(ValueError, match="Gas temperature"):
        process.execute(aerosol, DT)
    after = _cpu_batch.arrays(aerosol)
    assert after.keys() == originals.keys()
    for name, values in after.items():
        assert values is originals[name]
        npt.assert_array_equal(values, before[name])

    aerosol.environment.temperature[1] = TEMPERATURE
    humid, humid_process = illuminated_state()
    humid.particles.volume[0] = 4.0
    humid.gas.concentration[0] = before["gas.concentration"][1]
    process.execute(aerosol, DT)
    process.execute(single, DT)
    humid_process.execute(humid, DT)
    for box, reference in enumerate((single, humid)):
        npt.assert_allclose(
            aerosol.particles.masses[box],
            reference.particles.masses[0],
            rtol=1e-12,
            atol=0,
        )
        npt.assert_allclose(
            aerosol.gas.concentration[box],
            reference.gas.concentration[0],
            rtol=1e-12,
            atol=0,
        )
        for key, values in reference.fields.items():
            npt.assert_allclose(
                aerosol.fields[key][box],
                values[0],
                rtol=1e-12,
                atol=0,
                err_msg=key,
            )
    assert aerosol.gas.concentration[0, 1] > before["gas.concentration"][0, 1]
    assert np.all(
        aerosol.particles.masses[0, :2, 0]
        < before["particles.masses"][0, :2, 0]
    )
    npt.assert_array_equal(
        aerosol.gas.concentration[1], before["gas.concentration"][1]
    )
    npt.assert_array_equal(
        aerosol.particles.masses[1], before["particles.masses"][1]
    )
    absorbed = aerosol.fields["optical_heating.absorbed_energy"]
    # Identical particles and light, but the second volume is 100 times larger.
    assert absorbed[0] > 0
    npt.assert_allclose(absorbed[1], absorbed[0] / 100, rtol=1e-13, atol=0)
    latent = aerosol.fields["optical_heating.latent_energy"]
    assert latent[0] > 0 and latent[1] == 0
