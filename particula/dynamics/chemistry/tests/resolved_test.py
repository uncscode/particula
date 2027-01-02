"""Resolved particle chemistry, evolving geometry and shared gas references."""

from contextlib import nullcontext
from copy import deepcopy

import numpy as np
import pytest
from particula import Aerosol, ProcessRegistry
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.process import ChemistrySolver
from particula.dynamics.chemistry.resolved import ResolvedChemistry
from particula.execution.cpu_simulation import CPUSimulation
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData
from scipy.constants import R
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


def material(name, mass, elements):
    """Return the versioned material entry for a named product or precursor."""
    return (
        f"particle:{name}",
        {"molar_mass_kg_per_mol": mass, "elements": elements},
    )


def experiment(case, equal=False, solver=None):
    """Two closed boxes with unequal volumes, weights, and a spare slot."""
    uptake = case == "uptake"
    n = np.array([[1e-17, 2e-17, 0], [3e-17, 1e-17, 0]])
    counts = np.array([[3e12, 8e12, 0], [1.2e13, 4e12, 0]])
    masses = np.zeros((2, 3, 4))
    masses[:, :, 0] = n * 0.05
    catalog = {}
    if uptake:
        catalog = dict(
            [material("P", 0.04, {"X": 1}), material("Q", 0.04, {"X": 1})]
        )
        catalog["gas:X"] = {"elements": {"X": 1}}
        lanes = {"particle:P": 3, "particle:Q": 1}
        reactions = [
            {
                "id": s,
                "reactants": {"gas:X": 1},
                "products": {f"particle:{s}": 1},
                "rate": {"type": "reactive_uptake", "gamma": g},
            }
            for s, g in [("P", 0.006), ("Q", 0.002)]
        ]
    else:
        catalog = dict(
            [
                material("A", 0.01, {"A": 1}),
                material("B", 0.02, {"B": 1}),
                material("C", 0.03, {"A": 1, "B": 1}),
            ]
        )
        lanes = {"particle:A": 3, "particle:B": 2, "particle:C": 1}
        masses[:, :, 3] = n * 0.01
        masses[:, :, 2] = n * 0.02
        reactions = [
            {
                "id": "combine",
                "reactants": {"particle:A": 1, "particle:B": 1},
                "products": {"particle:C": 1},
                "rate": {
                    "type": "arrhenius",
                    "A": 0.0006,
                    "b": 1,
                    "T_ref_K": 298.0,
                    "Ea_J_per_mol": 200.0,
                    "units": "m^3/mol/s",
                },
            }
        ]
    record = {
        "version": 2,
        "basis": "mol/m^3-phase",
        "species": catalog,
        "reactions": reactions,
    }
    density = (
        np.array([1000.0, 1600.0, 800.0, 1200.0])
        if not equal
        else np.full(4, 1000.0)
    )
    state = Aerosol(
        particles=ParticleData(
            masses=masses,
            population=counts,
            charge=np.zeros_like(n),
            density=density,
            volume=np.array([1.0, 2.0]),
            distribution_type="particle_resolved",
        ),
        gas=GasData(
            ["spare", "X"],
            np.array([0.02, 0.04]),
            np.array([[1.0e-7, 1e-6], [3.0e-6, 2e-6]]),
            np.zeros(2, bool),
        ),
        environment=EnvironmentData(
            temperature=np.array([298.0, 318.0]),
            pressure=np.full(2, 1000.0),
            saturation_ratio=np.zeros((2, 2)),
        ),
    )
    mechanism = ReactionMechanism.from_dict(record)
    bound = mechanism.bind_resolved(state, lanes)
    return (
        state,
        ResolvedChemistry(
            bound, solver or ChemistrySolver(rtol=1e-9, atol=1e-17)
        ),
        lanes,
    )


def _bulk_reference(mass, density, temp, v, duration):
    out = mass.copy()
    n = mass[:, 3] / 0.01
    dv = 0.01 / density[3] + 0.02 / density[2] - 0.03 / density[1]
    k = 0.0006 * (temp / 298) * np.exp(-200 / (8.31446261815324 * temp))
    for slot, n0 in enumerate(n):

        def elapsed(f, v0=v[slot], n0=n0):
            return ((v0 / n0 - dv) * (1 / f - 1) + dv * np.log(1 / f)) / k

        f = brentq(lambda x: elapsed(x) - duration, 1e-10, 1.0, xtol=1e-14)
        out[slot, 1:] = [
            0.03 * n0 * (1 - f),
            0.02 * n0 * f,
            0.01 * n0 * f,
        ]
    return out


def _uptake_reference(mass, density, temp, v, duration, concentration, weights):
    out = mass.copy()
    # Constant branching probabilities give both products a common
    # deposited volume per incoming mole. All radii gain the same dr.
    fraction = np.array([0.25, 0.75])
    vm = 0.04 * (fraction @ (1 / density[[1, 3]]))
    speed = np.sqrt(8 * 8.31446261815324 * temp / (np.pi * 0.04))
    r0 = np.cbrt(v * 3 / (4 * np.pi))

    c0 = concentration / 0.04

    def gained(z):
        return 4 * np.pi * z * (r0 * r0 + r0 * z + z * z / 3) / vm

    def growth(t, z):
        return 0.008 * speed / 4 * vm * (c0 - weights @ gained(z))

    sol = solve_ivp(
        growth,
        (0, duration),
        [0.0],
        method="DOP853",
        rtol=3e-13,
        atol=1e-24,
    )
    assert sol.success
    deposited = gained(sol.y[0, -1])
    remaining = 0.04 * (c0 - weights @ deposited)
    out[:, 1] = 0.04 * deposited * fraction[0]
    out[:, 3] = 0.04 * deposited * fraction[1]
    return remaining, out


def reference(state, case, duration):
    """Solve the scalar volume integral or common radial growth independently."""
    p = state.particles
    out = p.masses.copy()
    gas = state.gas.concentration.copy()
    for b, temp in enumerate(state.environment.temperature):
        active = p.population[b] > 0
        mass = p.masses[b, active]
        v = (mass / p.density).sum(axis=1)
        if case == "bulk":
            out[b, active] = _bulk_reference(mass, p.density, temp, v, duration)
        else:
            gas[b, 1], out[b, active] = _uptake_reference(
                mass,
                p.density,
                temp,
                v,
                duration,
                gas[b, 1],
                p.population[b, active] / p.volume[b],
            )
    return gas, out


def owner_for(state, process, device, dt, *, independent_bulk=False):
    """Create the requested backend without a device fallback."""
    if device == "numpy":
        return nullcontext(CPUSimulation(state, process, time_step=dt)), None
    wp = pytest.importorskip("warp")
    from particula.dynamics.chemistry.resolved_adapter import (
        ResolvedChemistryAdapter,
    )

    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    registry = ProcessRegistry()
    registry.register(
        ResolvedChemistry,
        ResolvedChemistryAdapter(independent_bulk=independent_bulk),
    )
    return process.prepare(
        state, device=device, time_step=dt, process_registry=registry
    ), registry


def _advance(sim, stop):
    if isinstance(sim, CPUSimulation):
        sim.step(stop)
    else:
        sim.step()


def _snapshot(sim, step, time):
    if isinstance(sim, CPUSimulation):
        assert sim.time == time
    else:
        sim.synchronize()
        assert sim.current_time == time
    assert sim.completed_steps == step
    return sim.snapshot()


def _check_metadata(actual, expected, *, vapor_pressure=None):
    """Check fixed inputs, with saturation derived by prepared condensation."""
    assert actual.gas.name == expected.gas.name
    for field in ("molar_mass", "partitioning"):
        np.testing.assert_array_equal(
            getattr(actual.gas, field), getattr(expected.gas, field)
        )
    for field in ("temperature", "pressure"):
        np.testing.assert_array_equal(
            getattr(actual.environment, field),
            getattr(expected.environment, field),
        )
    if vapor_pressure is None:
        np.testing.assert_array_equal(
            actual.environment.saturation_ratio,
            expected.environment.saturation_ratio,
        )
    else:
        partial_pressure = (
            actual.gas.concentration
            / expected.gas.molar_mass
            * R
            * expected.environment.temperature[:, None]
        )
        np.testing.assert_allclose(
            actual.environment.saturation_ratio,
            partial_pressure / vapor_pressure,
            rtol=8 * np.finfo(float).eps,
            atol=0,
        )
    assert (
        actual.particles.distribution_type
        == expected.particles.distribution_type
    )
    for field in ("population", "volume", "density", "charge"):
        np.testing.assert_array_equal(
            getattr(actual.particles, field), getattr(expected.particles, field)
        )


def _same_state(actual, expected):
    """Compare same-device state, including each phase in kg/m³ and kg."""
    _check_metadata(actual, expected)
    np.testing.assert_array_equal(
        actual.gas.concentration, expected.gas.concentration
    )
    np.testing.assert_array_equal(
        actual.gas.concentration * actual.particles.volume[:, None],
        expected.gas.concentration * expected.particles.volume[:, None],
    )
    for field in ("masses", "species_mass_density", "species_mass_inventory"):
        np.testing.assert_array_equal(
            getattr(actual.particles, field), getattr(expected.particles, field)
        )


def _check_interval(state, result, case, duration):
    """Compare each mapped species, then close each modeled element."""
    expected_gas, expected_particle = reference(state, case, duration)
    counts = state.particles.population
    initial_mass = state.particles.masses
    volume = state.particles.volume
    initial_gas = state.gas.concentration
    _check_metadata(result, state)
    assert np.all(result.gas.concentration >= 0)
    assert np.all(result.particles.masses >= 0)
    if case == "bulk":
        np.testing.assert_array_equal(result.gas.concentration, initial_gas)
    else:
        np.testing.assert_array_equal(result.particles.masses[:, :, 2], 0)
    for field, scale in (
        ("species_mass_density", np.ones_like(volume)),
        ("species_mass_inventory", volume),
    ):
        delta = getattr(result.particles, field) - getattr(
            state.particles, field
        )
        if case == "bulk":
            # A and B each contribute one mole per mole of C.
            gain = delta[:, 1]
            equivalents = (-3 * delta[:, 3], -1.5 * delta[:, 2])
        else:
            gain = (initial_gas[:, 1] - result.gas.concentration[:, 1]) * scale
            equivalents = (delta[:, 3] / 0.75, delta[:, 1] / 0.25)
        for equivalent in equivalents:
            np.testing.assert_allclose(equivalent, gain, rtol=1e-12, atol=1e-22)
    np.testing.assert_allclose(
        result.gas.concentration, expected_gas, rtol=5e-8, atol=1e-16
    )
    np.testing.assert_allclose(
        result.particles.masses, expected_particle, rtol=4e-8, atol=1e-32
    )
    np.testing.assert_array_equal(
        result.particles.masses[:, :, 0], initial_mass[:, :, 0]
    )
    np.testing.assert_array_equal(result.particles.masses[:, 2], 0.0)
    np.testing.assert_array_equal(
        result.gas.concentration[:, 0], initial_gas[:, 0]
    )
    np.testing.assert_allclose(
        result.gas.concentration.sum(axis=1) * volume
        + (result.particles.masses.sum(axis=2) * counts).sum(axis=1),
        initial_gas.sum(axis=1) * volume
        + (initial_mass.sum(axis=2) * counts).sum(axis=1),
        rtol=1e-12,
        atol=1e-22,
    )


@pytest.mark.parametrize(
    "case,equal", [("bulk", True), ("bulk", False), ("uptake", False)]
)
@pytest.mark.parametrize("device", ["numpy", "cpu", "cuda:0"])
@pytest.mark.parametrize("volume", [1.0, 0.25])
def test_resolved_reference_and_restart(case, equal, device, volume):
    """Check both sides of a restart, including the sub-unit box."""
    state, process, _ = experiment(case, equal)
    state.particles.volume[0] = volume
    state.particles.population[0] *= volume
    initial = deepcopy(state)
    owner, registry = owner_for(state, process, device, 0.75)
    with owner as sim:
        _same_state(_snapshot(sim, 0, 0.0), initial)
        _advance(sim, 0.75)
        middle = _snapshot(sim, 1, 0.75)
        _check_interval(initial, middle, case, 0.75)
        cp = sim.checkpoint()
        _advance(sim, 1.5)
        result = _snapshot(sim, 2, 1.5)
        _check_interval(initial, result, case, 1.5)
        _same_state(state, initial)
        if device == "numpy":
            resumed = nullcontext(CPUSimulation.resume(cp, process))
        else:
            final = sim.checkpoint()
            resumed = process.resume(cp, process_registry=registry)
    with resumed as sim:
        _same_state(_snapshot(sim, 1, 0.75), middle)
        _advance(sim, 1.5)
        _same_state(_snapshot(sim, 2, 1.5), result)
        if device != "numpy":
            assert sim.checkpoint().extension_state == final.extension_state


def test_binding_and_rejections(tmp_path):
    """Round-trip physical identity and reject ambiguous or stale layouts."""
    state, process, lanes = experiment("uptake")
    mechanism = process.bound.mechanism
    for ext in ("json", "yaml"):
        path = tmp_path / f"mechanism.{ext}"
        mechanism.save(path)
        assert (
            ReactionMechanism.load(path).bind_resolved(state, lanes)
            == process.bound
        )
    with pytest.raises(ValueError, match="explicitly map"):
        mechanism.bind_resolved(state, {})
    with pytest.raises(ValueError, match="distinct columns"):
        mechanism.bind_resolved(state, dict.fromkeys(lanes, 1))
    for field, change, msg in [
        ("rate", {"type": "reactive_uptake", "gamma": 1.0}, "probabilities"),
        ("products", {"particle:P": 2}, "do not balance"),
        (
            "rate",
            {"type": "constant", "k": 1.0, "units": "1/s"},
            "single concentration phase",
        ),
    ]:
        record = mechanism.to_dict()
        record["reactions"][0][field] = change
        with pytest.raises(ValueError, match=msg):
            ReactionMechanism(record).bind_resolved(state, lanes)
    record = mechanism.to_dict()
    record["species"]["particle:P"]["elements"] = {"Y": 1}
    with pytest.raises(ValueError, match="elemental imbalance"):
        ReactionMechanism(record).bind_resolved(state, lanes)
    record = mechanism.to_dict()
    record["basis"] = "mol/m^3-air"
    with pytest.raises(ValueError, match="basis"):
        ReactionMechanism.from_dict(record).bind_resolved(state, lanes)
    state.particles.density[1] *= 2
    before = state.gas.concentration.copy()
    with pytest.raises(ValueError, match="rebind"):
        process.execute(state, 1.0)
    np.testing.assert_array_equal(state.gas.concentration, before)


@pytest.mark.parametrize("device", ["numpy", "cpu", "cuda:0"])
def test_depletion_and_refinement(device):
    """Resolve shrinking gas concentration and verify refinement independently."""
    errors = []
    for tol in (1e-4, 1e-8):
        state, process, _ = experiment(
            "uptake", solver=ChemistrySolver(rtol=tol, atol=1e-18)
        )
        inputs = deepcopy(state)
        g, p = reference(state, "uptake", 3.0)
        initial = state.gas.concentration.copy()
        owner, _ = owner_for(state, process, device, 3.0)
        with owner as sim:
            if device == "numpy":
                sim.step(3.0)
            else:
                sim.step()
            result = _snapshot(sim, 1, 3.0)
            _check_metadata(result, inputs)
        errors.append(
            (
                np.max(np.abs(result.gas.concentration - g)),
                np.max(np.abs(result.particles.masses - p)),
            )
        )
        owner, _ = owner_for(state, process, device, 45.0)
        with owner as sim:
            if device == "numpy":
                sim.step(45.0)
            else:
                sim.step()
            depleted = _snapshot(sim, 1, 45.0)
            _check_metadata(depleted, inputs)
        if tol == 1e-8:
            _check_interval(inputs, depleted, "uptake", 45.0)
        left = depleted.gas.concentration[:, 1]
        assert np.all((left >= 0) & (left < 1e-6 * initial[:, 1]))
        added = (depleted.particles.masses - state.particles.masses).sum(axis=2)
        np.testing.assert_allclose(
            (added * state.particles.population).sum(axis=1),
            (initial[:, 1] - left) * state.particles.volume,
            rtol=1e-12,
            atol=1e-22,
        )
    assert np.all(np.array(errors[1]) < np.array(errors[0]) / 10)


def test_capture_and_configuration_identity():
    """Compare actual CUDA graph replay with ordinary launches and restore."""
    state, process, lanes = experiment("uptake")
    inputs = deepcopy(state)
    eager, registry = owner_for(state, process, "cuda:0", 0.25)
    captured, _ = owner_for(state, process, "cuda:0", 0.25)
    with eager as baseline, captured as graph:
        graph.capture()
        assert graph.current_time == 0.0
        for _ in range(2):
            graph.step()
            baseline.step()
        a, b = _snapshot(graph, 2, 0.5), _snapshot(baseline, 2, 0.5)
        _check_metadata(a, inputs)
        _same_state(a, b)
        cp = graph.checkpoint()
        graph.step()
        with process.resume(cp, process_registry=registry) as restored:
            restored.capture()
            restored.step()
            final = _snapshot(graph, 3, 0.75)
            _check_metadata(final, inputs)
            _same_state(_snapshot(restored, 3, 0.75), final)
        changed = ResolvedChemistry(
            process.bound.mechanism.bind_resolved(
                state, {k: 4 - v for k, v in lanes.items()}
            ),
            process.solver,
        )
        with pytest.raises(ValueError):
            changed.resume(cp, process_registry=registry)
        changed_solver = ResolvedChemistry(process.bound, ChemistrySolver())
        with pytest.raises(ValueError):
            changed_solver.resume(cp, process_registry=registry)
    state.particles.density[1] *= 2
    before = deepcopy(state)
    with pytest.raises(ValueError, match="rebind"):
        owner_for(state, process, "cuda:0", 0.25)
    _same_state(state, before)


@pytest.fixture
def failed_trial_case():
    """Use the same two-box state for rollback and device preflight."""
    state, process, _ = experiment(
        "uptake", solver=ChemistrySolver(first_step=1.0, max_trials=1)
    )
    state.gas.concentration[0, 1] = 1e-30
    return state, process


def test_failed_trials_and_preflight_budget(failed_trial_case):
    """A failure in the second box leaves the input intact."""
    state, process = failed_trial_case
    original_gas = state.gas.concentration.copy()
    original = state.particles.masses.copy()
    with pytest.raises(RuntimeError, match="maximum trial count"):
        process.execute(state, 1.0)
    np.testing.assert_array_equal(state.particles.masses, original)
    np.testing.assert_array_equal(state.gas.concentration, original_gas)
    sim = CPUSimulation(state, process, time_step=1.0)
    with pytest.raises(RuntimeError, match="maximum trial count"):
        sim.step(1.0)
    _same_state(_snapshot(sim, 0, 0.0), state)
    state.particles.population[1, 2] = 1
    with pytest.raises(ValueError, match="slot"):
        process.validate(state)


def test_resolved_device_preflight_budget(failed_trial_case):
    """Reject insufficient workspace before preparing a device solve."""
    pytest.importorskip("warp")
    from particula.dynamics.chemistry.resolved_adapter import (
        ResolvedChemistryAdapter,
    )

    state, process = failed_trial_case
    with pytest.raises(ValueError, match="scratch bytes"):
        ResolvedChemistryAdapter(workspace_bytes=1).plan(process, state)


def _condensation(state):
    """Only the spare vapor may enter material column two."""
    import particula as par
    from particula.dynamics.condensation.species_mapping import (
        CondensationSpeciesMap,
    )

    return par.dynamics.MassCondensation(
        par.dynamics.CondensationIsothermal(
            molar_mass=state.gas.molar_mass.copy(),
            activity_strategy=par.particles.ActivityIdealMolar(
                np.array([0.05, 0.04, 0.02, 0.04])
            ),
            surface_strategy=par.particles.SurfaceStrategyVolume(
                density=1000.0
            ),
            vapor_pressure_strategy=par.gas.ConstantVaporPressureStrategy(
                1e-20
            ),
            species_map=CondensationSpeciesMap(
                tuple(state.gas.name), ((0, 2),)
            ),
        )
    )


@pytest.mark.parametrize("device", ["numpy", "cpu", "cuda:0"])
def test_condensation_precedes_reactive_uptake(device):
    """Condensation grows surface area before a distinct gas reacts on it."""
    state, chemistry, _ = experiment("uptake")
    state.gas.partitioning[0] = True
    duration = 0.05
    cond = _condensation(state)
    inputs = deepcopy(state)
    solo, _ = owner_for(state, cond, device, duration)
    combined, _ = owner_for(state, cond | chemistry, device, duration)
    with solo as first, combined as run:
        if device == "numpy":
            first.step(duration)
            run.step(duration)
        else:
            first.step()
            run.step()
        mid = _snapshot(first, 1, duration)
        actual = _snapshot(run, 1, duration)
    for result in (mid, actual):
        _check_metadata(
            result, inputs, vapor_pressure=None if device == "numpy" else 1e-20
        )
    assert np.all(mid.gas.concentration[:, 0] < state.gas.concentration[:, 0])
    np.testing.assert_array_equal(
        mid.gas.concentration[:, 1], state.gas.concentration[:, 1]
    )
    expected_gas, expected_mass = reference(mid, "uptake", duration)
    np.testing.assert_allclose(
        actual.gas.concentration, expected_gas, rtol=5e-8, atol=1e-16
    )
    np.testing.assert_allclose(
        actual.particles.masses, expected_mass, rtol=5e-8, atol=1e-32
    )
    np.testing.assert_allclose(
        (actual.gas.concentration - state.gas.concentration).sum(axis=1)
        * state.particles.volume,
        -(
            (actual.particles.masses - state.particles.masses).sum(axis=2)
            * state.particles.population
        ).sum(axis=1),
        rtol=1e-11,
        atol=1e-22,
    )


def _split(state, pipeline, device, steps):
    dt = 0.05 / steps
    inputs = deepcopy(state)
    owner, _ = owner_for(state, pipeline, device, dt)
    with owner as sim:
        for _ in range(steps):
            _advance(sim, 0.05)
        result = _snapshot(sim, steps, 0.05)
    _check_metadata(
        result, inputs, vapor_pressure=None if device == "numpy" else 1e-20
    )
    np.testing.assert_array_equal(
        result.particles.masses[:, :, 0], inputs.particles.masses[:, :, 0]
    )
    np.testing.assert_array_equal(result.particles.masses[:, 2], 0.0)
    volume = inputs.particles.volume
    gas_loss = inputs.gas.concentration - result.gas.concentration
    assert np.all(gas_loss > 0)
    for field, scale in (
        ("species_mass_density", np.ones_like(volume)),
        ("species_mass_inventory", volume),
    ):
        gain = getattr(result.particles, field) - getattr(
            inputs.particles, field
        )
        # Distinct vapor inventories must close even if the total is correct.
        expected = np.column_stack(
            (gas_loss[:, 0], 0.25 * gas_loss[:, 1], 0.75 * gas_loss[:, 1])
        )
        np.testing.assert_allclose(
            gain[:, [2, 1, 3]],
            expected * scale[:, None],
            rtol=1e-11,
            atol=1e-22,
        )
    return result


@pytest.mark.parametrize("device", ["numpy", "cpu", "cuda:0"])
def test_split_order_refinement(device):
    """Uptake first sees the initial area. Both orders approach one limit."""
    state, chemistry, _ = experiment("uptake")
    state.gas.partitioning[0] = True
    cond = _condensation(state)
    gas, mass = reference(state, "uptake", 0.05)
    differences = []
    for steps in (1, 2, 4):
        first = _split(state, chemistry | cond, device, steps)
        last = _split(state, cond | chemistry, device, steps)
        if steps == 1:
            np.testing.assert_allclose(
                first.gas.concentration[:, 1], gas[:, 1], rtol=5e-8, atol=1e-16
            )
            np.testing.assert_allclose(
                first.particles.masses[:, :, [1, 3]],
                mass[:, :, [1, 3]],
                rtol=5e-8,
                atol=1e-32,
            )
        differences.append(
            first.gas.concentration[:, 1] - last.gas.concentration[:, 1]
        )
    assert np.all(np.array(differences) > 0)
    assert np.all(np.diff(differences, axis=0) < 0)


def _mixed_reference(state, duration, max_step=np.inf):
    """Track shares of initial X converted to gas isomer, fresh and aged."""
    p = state.particles
    gas = state.gas.concentration.copy()
    mass = p.masses.copy()
    counts = p.population[0, :2]
    per_particle = gas[0, 1] * p.volume[0] / counts
    speed = np.sqrt(8 * R * state.environment.temperature[0] / (np.pi * 0.04))
    core = mass[0, :2, 0] / 1000

    def derivative(time, shares):
        remaining = 1 - shares.sum()
        fresh, aged = shares[1:3], shares[3:]
        volume = core + per_particle * (fresh / 1200 + aged / 1600)
        radius = np.cbrt(3 * volume / (4 * np.pi))
        collisions = (
            np.pi * radius**2 * speed * remaining * counts / p.volume[0]
        )
        aging = 0.5 * fresh
        return np.r_[
            0.25 * remaining,
            0.006 * collisions - aging,
            0.002 * collisions + aging,
        ]

    solution = solve_ivp(
        derivative,
        (0, duration),
        np.zeros(5),
        method="DOP853",
        rtol=3e-13,
        atol=1e-16,
        max_step=max_step,
    )
    assert solution.success
    shares = solution.y[:, -1]
    gas[0, 0] += gas[0, 1] * shares[0]
    gas[0, 1] *= 1 - shares.sum()
    gas[1, 1] *= np.exp(-0.25 * duration)
    gas[1, 0] += state.gas.concentration[1, 1] - gas[1, 1]
    mass[0, :2, 3] = per_particle * shares[1:3]
    mass[0, :2, 1] = per_particle * shares[3:]
    return gas, mass


def _mixed_experiment():
    state, original, lanes = experiment("uptake")
    state.particles.masses[1] = 0
    state.particles.population[1] = 0
    # Use equal mass isomers for an independent two-species gas invariant.
    state.gas.molar_mass[0] = 0.04
    record = original.bound.mechanism.to_dict()
    record["species"]["gas:spare"] = {"elements": {"X": 1}}
    for name, left, right, k in [
        ("gas conversion", "gas:X", "gas:spare", 0.25),
        ("aging", "particle:P", "particle:Q", 0.5),
    ]:
        record["reactions"].append(
            {
                "id": name,
                "reactants": {left: 1},
                "products": {right: 1},
                "rate": {"type": "constant", "k": k, "units": "1/s"},
            }
        )
    process = ResolvedChemistry(
        ReactionMechanism(record).bind_resolved(state, lanes),
        ChemistrySolver(rtol=1e-10, atol=1e-18),
    )
    return state, process


@pytest.mark.parametrize("device", ["numpy", "cpu", "cuda:0"])
def test_combined_network_and_empty_population(device):
    """Same mechanism includes gas conversion, uptake and bulk aging."""
    state, process = _mixed_experiment()
    inputs = deepcopy(state)
    duration = 1.0
    gas, mass = _mixed_reference(state, duration)
    owner, _ = owner_for(state, process, device, duration)
    with owner as sim:
        _advance(sim, duration)
        result = _snapshot(sim, 1, duration)
    _check_metadata(result, inputs)
    np.testing.assert_allclose(
        result.gas.concentration, gas, rtol=1e-8, atol=1e-16
    )
    np.testing.assert_allclose(
        result.particles.masses, mass, rtol=4e-8, atol=1e-32
    )
    np.testing.assert_allclose(
        result.gas.concentration[1].sum(),
        state.gas.concentration[1].sum(),
        rtol=1e-12,
    )
    np.testing.assert_array_equal(result.particles.masses[1], 0)
    gained = result.particles.masses[0] - state.particles.masses[0]
    assert np.all(gained[:2, 1] > gained[:2, 3] / 3)
    np.testing.assert_allclose(
        gained.sum(axis=1) @ state.particles.population[0],
        (state.gas.concentration[0] - result.gas.concentration[0]).sum()
        * state.particles.volume[0],
        rtol=1e-12,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("first_box_x", [1e-6, 1e-30])
def test_resident_trial_failure(device, first_box_x):
    """A failed multi-box device interval marks the owner unusable."""
    state, process, _ = experiment(
        "uptake", solver=ChemistrySolver(first_step=1.0, max_trials=1)
    )
    state.gas.concentration[0, 1] = first_box_x
    before = deepcopy(state)
    owner, _ = owner_for(state, process, device, 1.0)
    with owner as sim:
        with pytest.raises(ValueError, match="failure 110"):
            sim.step()
            sim.synchronize()
        with pytest.raises(RuntimeError, match="faulted"):
            sim.snapshot()
    _same_state(state, before)


@pytest.mark.parametrize("device", ["numpy", "cpu", "cuda:0"])
def test_rebind_reordered_materials(device):
    """Physical species follow explicit mappings across a storage permutation."""
    original, process, lanes = experiment("bulk")
    state, _, _ = experiment("bulk")
    order = [2, 0, 3, 1]
    state.particles.masses = state.particles.masses[:, :, order].copy()
    state.particles.density = state.particles.density[order].copy()
    with pytest.raises(ValueError, match="rebind"):
        process.validate(state)
    # Reorder the two gas columns as well as changing every particle lane.
    state.gas.name.reverse()
    state.gas.molar_mass = state.gas.molar_mass[::-1].copy()
    state.gas.concentration = state.gas.concentration[:, ::-1].copy()
    rebound = ResolvedChemistry(
        process.bound.mechanism.bind_resolved(
            state, {n: order.index(i) for n, i in lanes.items()}
        ),
        process.solver,
    )
    expected_gas, expected_mass = reference(original, "bulk", 0.5)
    owner, _ = owner_for(state, rebound, device, 0.5)
    with owner as sim:
        if device == "numpy":
            sim.step(0.5)
        else:
            sim.step()
        actual = sim.snapshot()
    np.testing.assert_array_equal(
        actual.gas.concentration, expected_gas[:, ::-1]
    )
    np.testing.assert_allclose(
        actual.particles.masses,
        expected_mass[:, :, order],
        rtol=4e-8,
        atol=1e-32,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_optimized_chemistry_subnormal_volume_and_workspace_cap(device):
    """Subnormal parcel volume preserves parity and workspace_bytes is enforced."""
    wp = pytest.importorskip("warp")
    from particula.dynamics.chemistry.resolved_adapter import (
        ResolvedChemistryAdapter,
    )

    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")

    vals = {}
    for mode in ("reference", "optimized"):
        state, old, _ = experiment("uptake")
        state.particles.volume[:] = 1e-310
        state.particles.population[:, :2] = 1e-298
        proc = ResolvedChemistry(old.bound, old.solver, algorithm_mode=mode)
        owner, _ = owner_for(state, proc, device, 0.02)
        with owner as sim:
            sim.step()
            vals[mode] = sim.snapshot().gas.concentration[:, -1]
    np.testing.assert_allclose(vals["optimized"], vals["reference"], rtol=1e-12)

    state_up, proc_up, _ = experiment("uptake")
    boxes, slots, ns = state_up.particles.masses.shape
    ng = len(proc_up.bound.gas_names)
    ref_bytes = (
        8
        * boxes
        * (8 * (ng + slots * ns) + 2 * slots + len(proc_up.bound.kinds))
    )
    reference = ResolvedChemistry(proc_up.bound, algorithm_mode="reference")
    ResolvedChemistryAdapter(workspace_bytes=ref_bytes).plan(
        reference, state_up
    )
    with pytest.raises(ValueError, match="scratch bytes"):
        ResolvedChemistryAdapter(workspace_bytes=ref_bytes - 1).plan(
            reference, state_up
        )
    with pytest.raises(ValueError, match="scratch bytes"):
        ResolvedChemistryAdapter(workspace_bytes=ref_bytes).plan(
            proc_up, state_up
        )

    # Pure bulk mechanisms should not pay for the uptake gas reduction scratch.
    state_bulk, proc_bulk, _ = experiment("bulk")
    boxes_b, slots_b, ns_b = state_bulk.particles.masses.shape
    ng_b = len(proc_bulk.bound.gas_names)
    ref_bulk = (
        8
        * boxes_b
        * (
            8 * (ng_b + slots_b * ns_b)
            + 2 * slots_b
            + len(proc_bulk.bound.kinds)
        )
    )
    bulk_cap = ref_bulk + 8 * ns_b + 8
    ResolvedChemistryAdapter(workspace_bytes=bulk_cap).plan(
        proc_bulk, state_bulk
    )
    with pytest.raises(ValueError, match=f"requires {bulk_cap} scratch bytes"):
        ResolvedChemistryAdapter(workspace_bytes=bulk_cap - 1).plan(
            proc_bulk, state_bulk
        )

    # Independent solves also need per-slot forcing and inert gas storage.
    per_slot = 8 * (ng_b + ns_b) + 2 + len(proc_bulk.bound.kinds) + ng_b + 2
    independent_cap = 8 * boxes_b * slots_b * per_slot
    ResolvedChemistryAdapter(
        workspace_bytes=independent_cap, independent_bulk=True
    ).plan(proc_bulk, state_bulk)
    with pytest.raises(ValueError, match=f"requires {independent_cap} scratch"):
        ResolvedChemistryAdapter(
            workspace_bytes=independent_cap - 1, independent_bulk=True
        ).plan(proc_bulk, state_bulk)


@pytest.mark.cuda
def test_multiblock_cuda_uptake_is_bitwise_deterministic():
    """CUDA multiblock uptake produces identical bits across repeated runs."""
    wp = pytest.importorskip("warp")
    if not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    state, proc, _ = experiment("uptake")
    rng = np.random.default_rng(179)
    n_slots = 1024
    state.particles.masses = np.tile(
        state.particles.masses[:, :1, :], (1, n_slots, 1)
    ) * rng.lognormal(0.0, 0.5, (2, n_slots, 1))
    state.particles.population = 1e9 * rng.lognormal(0.0, 1.0, (2, n_slots))
    state.particles.charge = np.zeros((2, n_slots))

    duration = 0.2
    expected_gas, expected_particle = reference(state, "uptake", duration)
    snapshots = []
    for _ in range(4):
        owner, _ = owner_for(state, proc, "cuda:0", duration)
        with owner as sim:
            sim.step()
            snapshots.append(sim.snapshot())
    # Use the same independent ODE reference and budgets as the restart case.
    np.testing.assert_allclose(
        snapshots[0].gas.concentration, expected_gas, rtol=5e-8, atol=1e-16
    )
    np.testing.assert_allclose(
        snapshots[0].particles.masses, expected_particle, rtol=4e-8, atol=1e-32
    )
    for snap in snapshots[1:]:
        np.testing.assert_array_equal(
            snap.gas.concentration, snapshots[0].gas.concentration
        )
        np.testing.assert_array_equal(
            snap.particles.masses, snapshots[0].particles.masses
        )
