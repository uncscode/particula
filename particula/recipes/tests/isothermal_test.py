"""Direct native reference and closed-box water accounting."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import particula as par
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.recipes import (
    resolve_simulation,
    run_simulation,
    save_aerosol,
    simulation_schema,
)

WATER = (
    Path(__file__).parents[1] / "fixtures" / "isothermal.json"
).read_bytes()


def water_box(volume=0.25, ratio=1.02):
    """Four liquid bins and a mapped second gas, with scaled raw counts."""
    radii = np.array([0.5, 1.0, 2.0, 4.0]) * 1e-6
    vapor = (
        par.gas.WaterBuckStrategy().saturation_concentration(
            molar_mass=0.01801528, temperature=298.15
        )
        * ratio
    )
    return par.Aerosol(
        particles=par.particles.ParticleData(
            masses=(4 * np.pi / 3 * 1000 * radii**3)[None, :, None],
            population=volume * np.array([[1.0, 2.0, 3.0, 4.0]]) * 1e9,
            charge=np.zeros((1, 4)),
            volume=np.array([volume]),
            density=np.array([1000.0]),
            distribution_type="discrete",
        ),
        gas=par.gas.GasData(
            name=["air", "water"],
            molar_mass=np.array([0.029, 0.01801528]),
            partitioning=np.array([False, True]),
            concentration=np.array([[1.1, vapor]]),
        ),
        environment=par.gas.EnvironmentData(
            [298.15], [101325.0], [[0.0, ratio]]
        ),
    )


def _direct_runnable(*, diffusion=2.5e-5, accommodation=1.0, tension=0.072):
    return par.dynamics.MassCondensation(
        par.dynamics.CondensationIsothermal(
            molar_mass=np.array([0.029, 0.01801528]),
            diffusion_coefficient=diffusion,
            accommodation_coefficient=accommodation,
            update_gases=True,
            species_map=CondensationSpeciesMap(("air", "water"), ((1, 0),)),
            activity_strategy=par.particles.ActivityIdealMass(),
            surface_strategy=par.particles.SurfaceStrategyVolume(
                tension, 1000.0
            ),
            vapor_pressure_strategy=par.gas.WaterBuckStrategy(),
        ),
        algorithm_mode="reference",
    )


def direct(volume=0.25, ratio=1.02, refinement=1):
    """Bypass the recipe, factory and recorder at matched times."""
    state = water_box(volume, ratio)
    runnable = _direct_runnable()
    masses, gases = [], []
    for step in range(20 * refinement + 1):
        if step:
            runnable.execute(state, time_step=1e-4 / refinement)
        if step % (5 * refinement) == 0:
            masses.append(state.particles.masses.copy())
            gases.append(state.gas.concentration.copy())
    return np.array(masses), np.array(gases)


@pytest.mark.parametrize("volume", [0.25, 2.0])
@pytest.mark.parametrize("ratio", [1.02, 0.98])
def test_native_transfer(tmp_path, volume, ratio):
    """Match all slots, both gas lanes and independent phase changes."""
    aerosol = tmp_path / "initial"
    save_aerosol(water_box(volume, ratio), aerosol)
    plan = resolve_simulation(WATER, aerosol=aerosol)
    result = run_simulation(WATER, aerosol=aerosol, output=tmp_path / "history")
    assert (
        plan.output_bytes
        == sum(a.nbytes for a in result.arrays.values())
        == 560
    )
    assert plan.slot_pair_steps == 0
    assert (
        result.metadata["source_identity"]["simulation_sha256"] == plan.sha256
    )
    assert result.metadata["numerical_settings"] == {
        "backend": "cpu_native",
        "device": "cpu",
        "algorithm_mode": "reference",
        "time_step_s": 1e-4,
        "steps": 20,
        "sub_steps": 1,
        "root_seed": None,
    }
    assert (
        result.metadata["configuration"]["processes"]
        == json.loads(WATER)["processes"]
    )
    a = result.arrays
    m, g = direct(volume, ratio)
    np.testing.assert_array_equal(a["time"], np.arange(5) * 0.0005)
    np.testing.assert_array_equal(a["particle_masses"], m)
    np.testing.assert_array_equal(a["gas_concentration"], g)
    np.testing.assert_array_equal(g[:, 0, 0], 1.1)
    counts = a["particle_population"][:, 0]
    np.testing.assert_array_equal(
        counts, np.tile(volume * 1e9 * np.arange(1, 5), (5, 1))
    )
    np.testing.assert_array_equal(a["volume"], volume)
    liquid = np.sum(counts * m[:, 0, :, 0], axis=1)
    vapor = g[:, 0, 1] * volume
    np.testing.assert_allclose(
        a["particle_mass_density"][:, 0, 0], liquid / volume, rtol=1e-15, atol=0
    )
    np.testing.assert_allclose(
        liquid + vapor, liquid[0] + vapor[0], rtol=2e-15, atol=0
    )
    np.testing.assert_allclose(
        liquid - liquid[0], vapor[0] - vapor, rtol=1e-11, atol=0
    )
    if volume == 0.25 and ratio == 1.02:
        # Net uptake in the simulation recipes guide, to the nearest 1e-9 kg.
        np.testing.assert_allclose(
            liquid[-1] - liquid[0], 1.664e-6, rtol=0, atol=5e-10
        )
    assert (liquid[-1] / liquid[0] - 1) * np.sign(ratio - 1) > 0.005


@pytest.mark.parametrize("ratio", [1.02, 0.98])
def test_timestep_refinement(ratio):
    """Halving dt halves matched-time slot mass and vapor differences."""
    histories = [direct(ratio=ratio, refinement=n) for n in (1, 2, 4)]
    for lane, bound in enumerate((5e-4, 9e-8)):
        coarse, middle, fine = (h[lane] for h in histories)
        change = np.max(abs(coarse / middle - 1))
        assert 0 < change < bound
        assert 0.49 < np.max(abs(middle / fine - 1)) / change < 0.51


INVALID = [
    ("algorithm_mode", "optimized"),
    ("parameters", {}),
    ("operation", "condensation.latent_heat"),
    ("version", "2"),
    ("parameters.distribution_type", "continuous_pdf"),
    ("parameters.gas_names", ["water", "water"]),
    ("parameters.water_gas_index", True),
    ("parameters.particle_material_index", 1),
    ("parameters.surface_tension_units", "dyn/cm"),
    ("parameters.surface_tension", False),
    ("parameters.diffusion_coefficient_units", "cm^2/s"),
    ("parameters.diffusion_coefficient", 0),
    ("parameters.accommodation_coefficient", 1.1),
    ("parameters.accommodation_coefficient_units", "1"),
    ("parameters.update_gases", 1),
    ("parameters.vapor_pressure", "import"),
    ("parameters.activity", "code"),
]


def changed(key, value):
    """Change a single process setting."""
    config = json.loads(WATER)
    node = config["processes"][0]
    if key.startswith("parameters."):
        node = node["parameters"]
    node[key.split(".")[-1]] = value
    return json.dumps(config)


@pytest.mark.parametrize(("key", "value"), INVALID)
def test_invalid_process(tmp_path, key, value):
    """Fail before opening the aerosol."""
    with pytest.raises(ValueError):
        resolve_simulation(changed(key, value), aerosol=tmp_path / "absent")


def test_schema():
    """Cover structural parity independently of installed base validation."""
    validator = pytest.importorskip("jsonschema").Draft202012Validator
    schema = simulation_schema()
    validator.check_schema(schema)
    check = validator(schema)
    check.validate(json.loads(WATER))
    for key, value in INVALID:
        assert not check.is_valid(json.loads(changed(key, value))), key


def test_binding_and_identity(tmp_path):
    """Reject mismatches before construction and keep transport in identity."""
    path = tmp_path / "input"
    state = water_box()
    save_aerosol(state, path)
    plan = resolve_simulation(WATER, aerosol=path)
    assert (
        resolve_simulation(
            changed("parameters.surface_tension", 0.07), aerosol=path
        ).sha256
        != plan.sha256
    )
    with patch.object(
        par.dynamics.CondensationFactory, "get_strategy"
    ) as build:
        for key, value in [
            ("gas_names", ["water", "air"]),
            ("water_gas_index", 2),
            ("water_gas_index", 0),
        ]:
            with pytest.raises(ValueError):
                resolve_simulation(
                    changed("parameters." + key, value), aerosol=path
                )
        for array, value in [
            (state.gas.partitioning, True),
            (state.gas.molar_mass, 0.028),
            (state.environment.temperature, 268.0),
            (state.particles.density, 900.0),
        ]:
            old = array.copy()
            array[:] = value
            save_aerosol(state, path)
            with pytest.raises(ValueError):
                run_simulation(WATER, aerosol=path, output=tmp_path / "history")
            array[:] = old
        build.assert_not_called()


def test_inventory_failure(tmp_path):
    """A nonconservative native update must not publish a new archive."""
    path = tmp_path / "input"
    save_aerosol(water_box(), path)
    output = tmp_path / "history"
    output.write_bytes(b"old")

    def leak(state, **kwargs):
        state.gas.concentration[0, 1] *= 0.999

    with patch.object(
        par.dynamics.MassCondensation, "execute", side_effect=leak
    ):
        with pytest.raises(ValueError, match="inventory"):
            run_simulation(WATER, aerosol=path, output=output)
    assert output.read_bytes() == b"old"


def test_transport_round_trip(tmp_path):
    """Replay nondefault SI settings against independently stepped water."""
    binding = tmp_path / "initial"
    save_aerosol(water_box(), binding)
    config = json.loads(WATER)
    process = config["processes"][0]
    process["parameters"].update(
        diffusion_coefficient=1.7e-5,
        accommodation_coefficient=0.35,
        surface_tension=0.061,
    )
    process["sub_steps"] = 2
    config["integration"].update(steps=5, time_step_s=2e-4)
    config["observations"]["every_steps"] = 3
    source = json.dumps(config).encode()
    plan = resolve_simulation(source, aerosol=binding)
    result = run_simulation(
        source,
        aerosol=binding,
        output=tmp_path / "history",
        expected_sha256=plan.sha256,
    )
    assert result.metadata["configuration"]["processes"] == [process]
    assert (
        result.metadata["source_identity"]["simulation_sha256"] == plan.sha256
    )
    np.testing.assert_array_equal(
        result.arrays["time"], np.array([0, 3, 5]) * 2e-4
    )

    # The last interval has only two outer steps. Advance the native
    # strategy one half step at a time without consulting the resolved plan.
    state = water_box()
    native = _direct_runnable(
        diffusion=1.7e-5, accommodation=0.35, tension=0.061
    )
    for row, updates in enumerate((0, 6, 4)):
        for _ in range(updates):
            native.execute(state, time_step=1e-4)
        np.testing.assert_array_equal(
            result.arrays["particle_masses"][row], state.particles.masses
        )
        np.testing.assert_array_equal(
            result.arrays["gas_concentration"][row], state.gas.concentration
        )


@pytest.mark.parametrize(
    "field",
    [
        "accommodation_coefficient",
        "diffusion_coefficient",
        "diffusion_coefficient_units",
        "surface_tension",
        "surface_tension_units",
    ],
)
def test_missing_transport_field(tmp_path, field):
    """Require explicit transport values and the units of dimensional inputs."""
    config = json.loads(WATER)
    del config["processes"][0]["parameters"][field]
    output = tmp_path / "history"
    with pytest.raises(ValueError, match=rf"missing \['{field}'\]"):
        run_simulation(
            json.dumps(config), aerosol=tmp_path / "absent", output=output
        )
    assert not output.exists()


def test_equal_substeps(tmp_path):
    """Two substeps match direct half steps, with default reference mode."""
    path = tmp_path / "input"
    save_aerosol(water_box(), path)
    config = json.loads(WATER)
    config["processes"][0]["sub_steps"] = 2
    del config["processes"][0]["algorithm_mode"]
    result = run_simulation(
        json.dumps(config), aerosol=path, output=tmp_path / "history"
    )
    masses, gases = direct(refinement=2)
    np.testing.assert_array_equal(result.arrays["particle_masses"], masses)
    np.testing.assert_array_equal(result.arrays["gas_concentration"], gases)


# For this water box the diffusion path leaves 2.31e-21 kg after 133
# native updates and exhausts the smallest bin on the next update.
_DEPLETION_STEP = 134


@pytest.mark.parametrize(
    ("steps", "sub_steps", "stride"),
    [
        (135, 1, 1),
        (135, 1, 135),
        (200, 1, 100),
        (68, 2, 68),
        (45, 3, 45),  # Depletion within the final outer step.
    ],
)
def test_depletion_stops_before_next_native_update(
    tmp_path, steps, sub_steps, stride
):
    """A depleted populated bin must never enter another native substep."""
    binding, output = tmp_path / "box", tmp_path / "history"
    save_aerosol(water_box(ratio=0.98), binding)
    config = json.loads(WATER)
    config["integration"].update(time_step_s=1e-4 * sub_steps, steps=steps)
    config["processes"][0]["sub_steps"] = sub_steps
    config["observations"]["every_steps"] = stride
    output.write_bytes(b"previous")
    masses = []
    original = par.dynamics.CondensationIsothermal.step

    def record_step(strategy, *args, **kwargs):
        particle, gas = original(strategy, *args, **kwargs)
        masses.append(particle.masses[0, 0, 0])
        return particle, gas

    with patch.object(par.dynamics.CondensationIsothermal, "step", record_step):
        with pytest.raises(ValueError, match="depleted"):
            run_simulation(json.dumps(config), aerosol=binding, output=output)
    assert len(masses) == _DEPLETION_STEP
    assert masses[-2] > 0 and masses[-1] == 0
    assert output.read_bytes() == b"previous"


@pytest.mark.parametrize("sub_steps", [1, 2])
def test_terminal_depletion_preserves_native_result(tmp_path, sub_steps):
    """Check the terminal observation against the last wet native rates."""
    binding = tmp_path / "box"
    state = water_box(ratio=0.98)
    save_aerosol(state, binding)
    config = json.loads(WATER)
    steps = _DEPLETION_STEP // sub_steps
    config["integration"].update(time_step_s=1e-4 * sub_steps, steps=steps)
    config["processes"][0]["sub_steps"] = sub_steps
    config["observations"]["every_steps"] = steps
    result = run_simulation(
        json.dumps(config), aerosol=binding, output=tmp_path / "history"
    )
    native = _direct_runnable()
    # The recipe checks depletion between independent calls. A single
    # subdivided call carries gas roundoff across those boundaries.
    for _ in range(_DEPLETION_STEP - 1):
        native.execute(state, time_step=1e-4)
    p = state.particles
    rate = native.condensation_strategy.mass_transfer_rate(
        p, state.gas, 298.15, 101325.0
    )
    assert np.all(rate < 0)
    masses = np.maximum(p.masses + 1e-4 * rate, 0)
    assert masses[0, 0, 0] == 0
    gas = state.gas.concentration.copy()
    gas[0, 1] += (
        np.sum((p.masses - masses)[..., 0] * p.population) / p.volume[0]
    )
    for key, expected in (
        ("particle_population", p.population),
        ("particle_masses", masses),
        ("gas_concentration", gas),
    ):
        np.testing.assert_array_equal(result.arrays[key][-1], expected)


def test_native_call_stops_at_last_wet_substep():
    """Only the first 133 substeps transfer water to the gas."""
    state = water_box(ratio=0.98)
    particles = state.particles
    before = particles.masses.copy()
    counts = particles.population.copy()
    gas = state.gas.concentration.copy()
    with pytest.raises(ValueError, match="occupied bin"):
        _direct_runnable().execute(
            state, time_step=_DEPLETION_STEP * 1e-4, sub_steps=_DEPLETION_STEP
        )
    assert particles.masses[0, 0, 0] > 0
    control = water_box(ratio=0.98)
    _direct_runnable().execute(
        control,
        time_step=(_DEPLETION_STEP - 1) * 1e-4,
        sub_steps=_DEPLETION_STEP - 1,
    )
    np.testing.assert_array_equal(particles.masses, control.particles.masses)
    np.testing.assert_array_equal(
        state.gas.concentration, control.gas.concentration
    )
    np.testing.assert_array_equal(particles.population, counts)
    loss = np.sum((before - particles.masses)[0, :, 0] * counts[0])
    assert loss > 0
    gas[0, 1] += loss / particles.volume[0]
    np.testing.assert_array_max_ulp(state.gas.concentration, gas, maxulp=1)


def test_disk_restart_matches_water_recipe(tmp_path):
    """Resume a half-complete water box and match uninterrupted CPU results."""
    from particula import _cpu_batch
    from particula.execution.cpu_restart import (
        load_cpu_checkpoint,
        save_cpu_checkpoint,
    )
    from particula.execution.cpu_simulation import CPUSimulation

    initial = water_box()
    aerosol = tmp_path / "initial"
    save_aerosol(initial, aerosol)
    history = run_simulation(
        WATER, aerosol=aerosol, output=tmp_path / "history"
    ).arrays
    process = _direct_runnable()
    owner = CPUSimulation(initial, process, time_step=1e-4)
    # A distant upper bound keeps every accepted step exactly 0.1 ms.
    for _ in range(10):
        owner.step(1.0)
    path = tmp_path / "water.restart"
    save_cpu_checkpoint(owner.checkpoint(), path)
    resumed = CPUSimulation.resume(load_cpu_checkpoint(path), process)
    for _ in range(10):
        owner.step(1.0)
        resumed.step(1.0)
    assert owner.completed_steps == resumed.completed_steps == 20
    assert owner.time == resumed.time
    result = resumed.snapshot()
    np.testing.assert_equal(
        _cpu_batch.arrays(result), _cpu_batch.arrays(owner.snapshot())
    )
    np.testing.assert_array_equal(
        result.particles.masses, history["particle_masses"][-1]
    )
    np.testing.assert_array_equal(
        result.gas.concentration, history["gas_concentration"][-1]
    )


def test_water_preflight_uses_configured_diffusion_path():
    """Check the Knudsen numbers evaluated before constructing a strategy."""
    from particula.recipes import _condensation

    state = water_box()
    params = json.loads(WATER)["processes"][0]["parameters"]
    with patch.object(
        _condensation,
        "get_vapor_transition_correction",
        wraps=par.particles.get_vapor_transition_correction,
    ) as correction:
        _condensation.check_water(state, params)
    speed = np.sqrt(8 * 8.31446261815324 * 298.15 / (np.pi * 0.01801528))
    np.testing.assert_allclose(
        correction.call_args.kwargs["knudsen_number"],
        3 * 2.5e-5 / (speed * state.particles.radii[0]),
        rtol=2e-14,
        atol=0,
    )


def test_isothermal_dispatch_stays_state_dependent(tmp_path):
    """Only execution binds gas order and live strategies to condensation."""
    binding = tmp_path / "water"
    save_aerosol(water_box(), binding)
    factory = par.dynamics.CondensationFactory()
    with patch.object(
        type(factory), "get_strategy", wraps=factory.get_strategy
    ) as build:
        plan = resolve_simulation(WATER, aerosol=binding)
        build.assert_not_called()
        result = run_simulation(
            WATER, aerosol=binding, output=tmp_path / "result"
        )
    build.assert_called_once()
    name, params = build.call_args.args
    assert name == "isothermal"
    np.testing.assert_array_equal(params["molar_mass"], [0.029, 0.01801528])
    assert isinstance(
        params["vapor_pressure_strategy"], par.gas.WaterBuckStrategy
    )
    assert (
        result.metadata["source_identity"]["simulation_sha256"] == plan.sha256
    )
