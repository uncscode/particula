"""Species accuracy when a chemistry trial spans one decay lifetime."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from particula import Aerosol
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.dynamics.chemistry.resolved import ResolvedChemistry
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData
from scipy.constants import R
from scipy.integrate import solve_ivp

INITIAL = 1e-8  # kg/m³ air
NUMBER = 1e8  # particles/m³ air
MOLAR_MASS = 0.04  # kg/mol for all three species


def _case(k, split, solver, *, budget=False, slots=1, mode="optimized"):
    volume = np.array([0.25, 4.0])
    radius = 1e-5 if split else 1e-6
    core = 4 * np.pi / 3 * radius**3 * 1000
    state = Aerosol(
        particles=ParticleData(
            masses=np.tile([core, 0.0], (2, slots, 1)),
            population=np.tile(volume[:, None] * NUMBER / slots, (1, slots)),
            charge=np.zeros((2, slots)),
            density=np.full(2, 1000.0),
            volume=volume,
            distribution_type="particle_resolved",
        ),
        gas=GasData(
            ["A", "B"],
            np.full(2, MOLAR_MASS),
            np.tile([INITIAL, 0.0], (2, 1)),
            np.zeros(2, bool),
        ),
        environment=EnvironmentData(
            np.full(2, 298.0), np.full(2, 101325.0), np.zeros((2, 2))
        ),
    )
    species = {
        name: dict(elements={"X": 1}, molar_mass_kg_per_mol=MOLAR_MASS)
        for name in ("gas:A", "gas:B", "particle:P")
    }
    conversion = dict(
        id="convert",
        reactants={"gas:A": 1},
        products={"gas:B": 1},
        rate=dict(type="constant", k=k, units="1/s"),
    )
    uptake = dict(
        id="deposit",
        reactants={"gas:B" if split else "gas:A": 1},
        products={"particle:P": 1},
        rate=dict(type="reactive_uptake", gamma=0.01),
    )
    if split:
        mechanism = ReactionMechanism(
            dict(
                version=1,
                basis="mol/m^3-air",
                reactions=[conversion],
                species={s: species[s] for s in ("gas:A", "gas:B")},
            )
        )
        gas = GasChemistry(
            mechanism.bind(state.gas), solver, track_budget=budget
        )
        if budget:
            gas.initialize_budget(state)
        species.pop("gas:A")
    resolved = ReactionMechanism(
        dict(
            version=2,
            basis="mol/m^3-phase",
            species=species,
            reactions=[uptake] if split else [conversion, uptake],
        )
    )
    sink = ResolvedChemistry(
        resolved.bind_resolved(state, {"particle:P": 1}),
        ChemistrySolver(rtol=1e-10, atol=1e-20) if split else solver,
        algorithm_mode=mode,
    )
    return state, (gas | sink) if split else sink, radius, core


def _check(state, k, duration, split, radius, core, rtol=5e-7):
    # Integrate kg/m³ air directly, with exact upstream decay for split runs.
    speed = np.sqrt(8 * R * 298 / (np.pi * MOLAR_MASS))
    collision = NUMBER * np.pi * radius**2 * speed * 0.01

    def rates(_, mass):
        a, b, product = mass
        area_ratio = (1 + product / (NUMBER * core)) ** (2 / 3)
        loss = collision * area_ratio * (b if split else a)
        return [0, -loss, loss] if split else [-k * a - loss, k * a, loss]

    a = INITIAL * np.exp(-k * duration) if split else INITIAL
    ref = solve_ivp(
        rates,
        (0, duration),
        [a, INITIAL - a, 0.0],
        method="DOP853",
        rtol=5e-13,
        atol=1e-30,
    )
    assert ref.success
    p = state.particles
    assert_array_equal(p.masses[:, :, 0], core)
    product = (p.masses[:, :, 1] * p.population).sum(axis=1) / p.volume
    actual = np.column_stack((state.gas.concentration, product))
    assert_allclose(
        actual.sum(axis=1) * p.volume, INITIAL * p.volume, rtol=1e-12, atol=0
    )
    for row in actual:
        assert_allclose(row, ref.y[:, -1], rtol=rtol, atol=0)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("k", [999.0, 999.999, 1000.0, 1000.001, 1001.0])
def test_default_trial(split, k):
    """Check both sides of cancellation with a default 1 ms trial."""
    state, step, radius, core = _case(k, split, ChemistrySolver(), budget=split)
    step.execute(state, time_step=1e-3)
    _check(state, k, 1e-3, split, radius, core)


@pytest.mark.parametrize("budget", [False, True])
@pytest.mark.parametrize("first", [1.0, 0.5])
def test_split_decay(budget, first):
    """Compare tight gas solves with and without cumulative reaction extents."""
    solver = ChemistrySolver(first_step=first, rtol=1e-11, atol=1e-20)
    state, step, radius, core = _case(1.0, True, solver, budget=budget)
    step.execute(state, time_step=1.0)
    _check(state, 1.0, 1.0, True, radius, core, rtol=5e-10)
    if budget:
        for i, volume in enumerate(state.particles.volume):
            report = step.processes[0].report(state, box=i)
            product = state.particles.masses[i, 0, 1] * NUMBER * volume
            assert_allclose(
                -report["species"]["B"]["other_processes"]["kg"],
                product,
                rtol=1e-10,
                atol=0,
            )


def test_one_trial_budget():
    """Reject one lifetime without publishing and keep a short trial intact."""
    solver = ChemistrySolver(
        first_step=1.0, max_trials=1, rtol=0, atol=(1e-10, 1e-10)
    )
    state, step, _, _ = _case(1.0, True, solver)
    gas = step.processes[0]
    original = state.gas.concentration.copy()
    with pytest.raises(RuntimeError, match="maximum trial count"):
        gas.execute(state, time_step=1.0)
    assert_array_equal(state.gas.concentration, original)

    # At a quarter lifetime the embedded difference is below atol,
    # while the unscaled midpoint difference would reject the trial.
    gas.execute(state, time_step=0.25)
    assert_allclose(
        state.gas.concentration[:, 0],
        INITIAL * np.exp(-0.25),
        rtol=2e-4,
        atol=0,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize(
    ("split", "slots", "mode"),
    [
        (True, 1, "optimized"),
        (False, 1, "reference"),
        (False, 1, "optimized"),
        (False, 2, "optimized"),
        (False, 1024, "optimized"),
    ],
)
def test_resident_trial(device, split, slots, mode):
    """Exercise resident gas, serial and tiled resolved controllers."""
    wp = pytest.importorskip("warp")
    from particula import ProcessRegistry
    from particula.dynamics.chemistry.adapter import GasChemistryAdapter
    from particula.dynamics.chemistry.resolved_adapter import (
        ResolvedChemistryAdapter,
    )

    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    state, step, radius, core = _case(
        1000.0, split, ChemistrySolver(), slots=slots, mode=mode
    )
    registry = ProcessRegistry()
    registry.register(GasChemistry, GasChemistryAdapter())
    registry.register(ResolvedChemistry, ResolvedChemistryAdapter())
    with step.prepare(
        state, device=device, time_step=1e-3, process_registry=registry
    ) as sim:
        sim.step()
        _check(sim.snapshot(), 1000.0, 1e-3, split, radius, core)
