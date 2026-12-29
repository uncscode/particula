"""Synthetic dusk and custom channel boundaries for issue #2197."""

import numpy as np
import pytest
from particula import Aerosol
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.execution.cpu_simulation import CPUSimulation
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData
from scipy.integrate import solve_ivp

K, J0, END = 1.1e4, 0.008, 600.0  # m^3/mol/s, 1/s, s
ELEMENTS = {
    "NO": {"N": 1, "O": 1},
    "NO2": {"N": 1, "O": 2},
    "O3": {"O": 3},
    "O2": {"O": 2},
}
NAMES = list(ELEMENTS)
MOLAR = np.array([0.030006, 0.046005, 0.047997, 0.031998])  # kg/mol
START = np.array([4e-10, 2e-9, 1.2e-6, 8.6])  # mol/m^3


def _mechanism(reverse=False):
    titration = {
        "id": "titration",
        "reactants": {"gas:NO": 1, "gas:O3": 1},
        "products": {"gas:NO2": 1, "gas:O2": 1},
        "rate": {"type": "constant", "k": K, "units": "m^3/mol/s"},
    }
    return ReactionMechanism.from_dict(
        {
            "version": 1,
            "basis": "mol/m^3-air",
            "species": {
                f"gas:{name}": {"elements": atoms}
                for name, atoms in ELEMENTS.items()
            },
            "reactions": [_light(), titration]
            if reverse
            else [titration, _light()],
        }
    )


def _light():
    return {
        "id": "light",
        "reactants": {"gas:NO2": 1, "gas:O2": 1},
        "products": {"gas:NO": 1, "gas:O3": 1},
        "orders": {"gas:O2": 0},
        "rate": {"type": "photolysis", "units": "1/s"},
    }


def _box(names=NAMES, masses=MOLAR, initial=START):
    return Aerosol(
        particles=ParticleData(
            masses=np.full((1, 1, 1), 1e-18),
            population=np.ones((1, 1)),
            charge=np.zeros((1, 1)),
            density=np.array([1000.0]),
            volume=np.ones(1),
            distribution_type="particle_resolved",
        ),
        gas=GasData(
            names, masses, (initial * masses)[None], np.zeros(len(names), bool)
        ),
        environment=EnvironmentData(
            temperature=np.array([298.0]),
            pressure=np.array([101325.0]),
            saturation_ratio=np.zeros((1, len(names))),
        ),
    )


def _frequency(t):
    return J0 * (1 - t / END)  # light fades linearly to zero


def _rates(t, y):
    net = _frequency(t) * y[1] - K * y[0] * y[2]
    return [net, -net, net]


SOLVER = ChemistrySolver(method="rk23", rtol=1e-9, atol=1e-20)


def _history():
    return {
        "format": "particula.photolysis/1",
        "channel": "light",
        "branching_included": True,
        "units": "1/s",
        "times_s": [0, END],
        "series": {
            "source": "model",
            "provenance": "synthetic dusk",
            "interpolation": "linear",
            "max_gap_s": END,
            "values": [J0, 0],
            "qc": [0, 0],
        },
    }


def _simulation(data, reverse=False):
    state = _box()
    process = GasChemistry(
        _mechanism(reverse).bind(state.gas), SOLVER, photolysis=data
    )
    process.initialize_budget(state)
    return CPUSimulation(state, process, time_step=END), process


@pytest.mark.parametrize("reverse", [True, False])
def test_dusk(reverse):
    """Compare to an independent reduced ODE and track both element budgets."""
    reference = solve_ivp(
        _rates,
        (0, END),
        START[:3],
        method="DOP853",
        rtol=1e-12,
        atol=1e-22,
        max_step=5,
    )
    assert reference.success
    data = _history()
    run, process = _simulation(data, reverse)
    data["series"]["values"][0] = 0
    run.step(END)
    final = run.snapshot()
    observed = final.gas.concentration[0] / MOLAR
    error = np.max(abs(observed[:2] - reference.y[:2, -1])) / START[:2].sum()
    assert error < SOLVER.rtol
    report = process.report(final)
    assert report["photolysis"] == _history()
    change = np.array(
        [report["species"][n]["chemistry"]["mol_m3"] for n in NAMES]
    )
    np.testing.assert_allclose(
        change, observed - START, atol=np.spacing(START[-1]), rtol=0
    )
    np.testing.assert_allclose(
        change @ [[1, 1], [1, 2], [0, 3], [0, 2]], 0, atol=1e-22
    )


def test_restart():
    """Restart inside a linear segment with an independently bound process."""
    run, process = _simulation(_history())
    run.step(257)
    checkpoint = run.checkpoint()
    _, fresh = _simulation(_history())
    resumed = CPUSimulation.resume(checkpoint, fresh)
    run.step(END)
    resumed.step(END)
    assert fresh.report(resumed.snapshot()) == process.report(run.snapshot())
    changed = _history()
    changed["series"]["provenance"] = "different source"
    _, incompatible = _simulation(changed)
    with pytest.raises(ValueError):
        CPUSimulation.resume(checkpoint, incompatible)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("units", "W/m^2"),
        ("channel", "titration"),
        ("branching_included", False),
        ("max_gap_s", 599),
        ("qc", [0, 1]),
        ("values", [J0]),
        ("provenance", ""),
        ("values", [J0, -1]),
    ],
)
def test_invalid_history(key, value):
    """Enforce the same input contract as the isolated branch."""
    data = _history()
    (data if key in data else data["series"])[key] = value
    with pytest.raises(ValueError):
        _simulation(data)


def test_missing_and_short_history():
    """Never infer darkness from missing measurements."""
    with pytest.raises(ValueError, match="missing J"):
        _simulation(None)
    run, _ = _simulation(_history())
    run.step(END)
    with pytest.raises(ValueError, match="outside photolysis"):
        run.step(END + 1)


def test_previous_at_knot():
    """Incoming stages use the old value and darkness stops the branch."""
    data = _history()
    data["times_s"] = [0, 213, END]
    data["series"].update(
        interpolation="previous", values=[J0, 0, J0], qc=[0] * 3
    )
    run, process = _simulation(data)
    run.step(END)
    split, other = _simulation(data)
    split.step(213)
    before = other.report(split.snapshot())["channels"]["light"]
    split.step(END)
    final = process.report(run.snapshot())
    assert final["channels"]["light"]["extent_mol_m3"] > 0
    assert (
        final["channels"]["light"]["extent_mol_m3"] == before["extent_mol_m3"]
    )
    np.testing.assert_array_equal(
        run.snapshot().gas.concentration, split.snapshot().gas.concentration
    )


def test_branch_boundaries():
    """Reject ambiguous and non-reactant frequency assignments."""
    record = _mechanism().to_dict()
    record["reactions"].append(dict(_light(), id="second"))
    with pytest.raises(ValueError, match="only one photolysis"):
        ReactionMechanism.from_dict(record)
    record["reactions"].pop()
    record["reactions"][1] = dict(
        _light(), orders={"gas:NO2": 0, "gas:O2": 0, "gas:NO": 1}
    )
    with pytest.raises(ValueError, match="first-order reactant"):
        ReactionMechanism.from_dict(record)
    record["reactions"].pop()
    thermal = ReactionMechanism.from_dict(record).bind(_box().gas)
    with pytest.raises(ValueError, match="custom network"):
        GasChemistry(thermal, photolysis=_history())


@pytest.mark.parametrize("thermal", [0.0, 0.004])
def test_one_relaxation_lifetime(thermal):
    """RK23's embedded estimate vanishes when (J + k) times h is one."""
    record = _mechanism().to_dict()
    record["reactions"][0].update(
        orders={"gas:O3": 0},
        rate={"type": "constant", "units": "1/s", "k": thermal},
    )
    state = _box()
    bound = ReactionMechanism.from_dict(record).bind(state.gas)
    data = _history()
    data["series"]["values"] = [J0 - thermal] * 2
    lifetime = 1 / J0
    solver = ChemistrySolver(
        rtol=1e-9, atol=1e-20, first_step=lifetime, max_step=lifetime
    )
    process = GasChemistry(bound, solver, photolysis=data)
    process.initialize_budget(state)
    run = CPUSimulation(state, process, time_step=lifetime)
    run.step(lifetime)
    equilibrium = START[:2].sum() * thermal / J0
    expected = equilibrium + (START[1] - equilibrium) * np.exp(-1)
    observed = run.snapshot().gas.concentration[0, 1] / MOLAR[1]
    assert abs(observed - expected) < solver.rtol * START[:2].sum()


def test_empty_downstream_chain():
    """A fourth transfer starts at zero and follows the equal-rate chain."""
    names = list("ABCDE")
    state = _box(names, np.full(5, 0.03), np.array([1.0, 0, 0, 0, 0]))
    record = {
        "version": 1,
        "basis": "mol/m^3-air",
        "species": {f"gas:{n}": {"elements": {"N": 2}} for n in names},
        "reactions": [
            {
                "id": "light" if a == "A" else a,
                "reactants": {f"gas:{a}": 1},
                "products": {f"gas:{b}": 1},
                "rate": {"type": "photolysis", "units": "1/s"}
                if a == "A"
                else {"type": "constant", "units": "1/s", "k": 0.01},
            }
            for a, b in zip(names[:-1], names[1:], strict=True)
        ],
    }
    data = _history()
    data["series"]["values"] = [0.01] * 2
    process = GasChemistry(
        ReactionMechanism.from_dict(record).bind(state.gas),
        SOLVER,
        photolysis=data,
    )
    process.initialize_budget(state)
    run = CPUSimulation(state, process, time_step=100)
    run.step(100)
    first = np.exp(-1) * np.array([1, 1, 1 / 2, 1 / 6])
    np.testing.assert_allclose(
        run.snapshot().gas.concentration[0] / 0.03,
        np.r_[first, 1 - first.sum()],
        atol=1e-9,
        rtol=0,
    )


def test_unresolved_network_flux():
    """A finite dose cannot silently disappear in a rounded stage rate."""
    record = _mechanism().to_dict()
    record["reactions"][0]["rate"]["k"] = 0
    state = _box()
    state.gas.concentration[0, 1] = 1e-20 * MOLAR[1]
    duration = 1e307
    data = _history()
    data["times_s"] = [0, duration]
    data["series"].update(values=[1e-307] * 2, max_gap_s=duration)
    solver = ChemistrySolver(atol=1e-30, first_step=duration, max_step=duration)
    process = GasChemistry(
        ReactionMechanism.from_dict(record).bind(state.gas),
        solver,
        photolysis=data,
    )
    process.initialize_budget(state)
    run = CPUSimulation(state, process, time_step=duration)
    with pytest.raises(ValueError, match="photolysis flux underflows"):
        run.step(duration)
