"""Size-dependent gas transport to resolved and statistical particles."""

import numpy as np
import pytest
import warp as wp
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.resolved import (
    ResolvedChemistry,
    _BoxKinetics,
)
from particula.dynamics.chemistry.statistical import StatisticalChemistry
from particula.dynamics.chemistry.tests.resolved_test import (
    experiment,
    owner_for,
)
from particula.dynamics.chemistry.tests.statistical_test import _fit
from particula.dynamics.condensation.statistical_condensation import (
    StatisticalCondensationLayout,
)
from scipy.constants import R
from scipy.integrate import solve_ivp

D = 1.2e-5
RADII = np.array([0.1e-6, 1e-6, 10e-6])
MASS = 0.064


def _case(radii=RADII):
    """Split the issue's total probability 3:1 across two products."""
    state, old, columns = experiment("uptake", equal=True)
    p = state.particles
    p.masses = np.zeros((2, len(radii), 4))
    p.masses[:, :, 0] = 1000 * (4 * np.pi / 3) * radii**3
    p.population = np.ones(p.masses.shape[:2])
    p.charge = np.zeros_like(p.population)
    state.environment.temperature[0] = 298.15
    state.gas.molar_mass[1] = MASS
    state.gas.concentration[0, 1] = 5e-9
    record = old.bound.mechanism.to_dict()
    for name in columns:
        record["species"][name]["molar_mass_kg_per_mol"] = MASS
    for row, gamma in zip(record["reactions"], (0.075, 0.025), strict=True):
        row["rate"].update(gamma=gamma, diffusion_m2_per_s=D)
    return state, record, columns, old.solver


@pytest.mark.parametrize("value", [0, -1, np.inf, np.nan, True, None, "0.1"])
def test_invalid_diffusion(value):
    """Only positive finite numbers are valid diffusivities."""
    _, record, _, _ = _case()
    record["reactions"][0]["rate"]["diffusion_m2_per_s"] = value
    with pytest.raises(ValueError, match="diffusion_m2_per_s"):
        ReactionMechanism(record)


@pytest.mark.parametrize("other", [None, 2 * D])
def test_common_transport(other, tmp_path):
    """Round-trip D and reject ambiguous diffusion for a shared gas."""
    state, record, columns, _ = _case()
    path = tmp_path / "uptake.yaml"
    ReactionMechanism(record).save(path)
    assert ReactionMechanism.load(path).to_dict() == record
    rate = record["reactions"][1]["rate"]
    if other is None:
        del rate["diffusion_m2_per_s"]
    else:
        rate["diffusion_m2_per_s"] = other
    with pytest.raises(ValueError, match="same diffusion_m2_per_s"):
        ReactionMechanism(record).bind_resolved(state, columns)


def test_initial_rates_and_limits():
    """Check the three published rates and both bounds before any growth."""
    radii = np.r_[1e-14, RADII, np.geomspace(1e-4, 1e2, 30)]
    state, record, columns, _ = _case(radii)
    bound = ReactionMechanism(record).bind_resolved(state, columns)
    kinetics = _BoxKinetics(bound, state)
    rate = kinetics.rate(0, kinetics.initial)[2:].reshape(-1, 4)
    k = rate.sum(axis=1) * kinetics.reference / kinetics.initial[1]
    np.testing.assert_allclose(
        k[1:4], [9.4537e-13, 6.1192e-11, 1.3161e-9], rtol=4e-5, atol=0
    )
    collision = (
        0.1 * np.sqrt(8 * R * 298.15 / (np.pi * MASS)) * np.pi * radii**2
    )
    continuum = 4 * np.pi * radii * D
    assert np.all((k > 0) & (k <= collision) & (k <= continuum))
    np.testing.assert_allclose(k[0], collision[0], rtol=1e-8, atol=0)
    np.testing.assert_allclose(k[-1], continuum[-1], rtol=2e-8, atol=0)


def _reference(temp, initial, weights, duration):
    """Integrate deposited kg per particle using the continuum flux form."""
    speed = np.sqrt(8 * R * temp / (np.pi * MASS))

    def transfer(_, gained):
        radius = np.cbrt(RADII**3 + gained * 3 / (4 * np.pi * 1000))
        kn = 3 * D / (speed * radius)
        gamma = 0.1
        beta = (
            0.75
            * gamma
            * (1 + kn)
            / (kn**2 + kn + 0.283 * gamma * kn + 0.75 * gamma)
        )
        return 4 * np.pi * radius * D * beta * (initial - weights @ gained)

    sol = solve_ivp(
        transfer,
        (0, duration),
        np.zeros(3),
        method="DOP853",
        rtol=1e-12,
        atol=1e-34,
    )
    assert sol.success
    return sol.y[:, -1]


@pytest.mark.parametrize("statistical", [False, True])
@pytest.mark.parametrize(
    "device, mode",
    [
        ("numpy", "optimized"),
        ("cpu", "reference"),
        ("cpu", "optimized"),
        ("cuda:0", "reference"),
        ("cuda:0", "optimized"),
    ],
)
def test_growing_mixed_sizes(device, mode, statistical):
    """Resolve separate branch gains and a single finite gas inventory."""
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    state, record, columns, solver = _case()
    duration = 1.0
    state.particles.population[:] = [1e10, 5e9, 2e8]
    weights = state.particles.population / state.particles.volume[:, None]
    initial = state.gas.concentration[:, 1].copy()
    expected = np.array(
        [
            _reference(temp, initial[b], weights[b], duration)
            for b, temp in enumerate(state.environment.temperature)
        ]
    )
    process = ResolvedChemistry(
        ReactionMechanism(record).bind_resolved(state, columns),
        solver,
        algorithm_mode=mode,
    )
    if statistical:
        fitted = _fit(state, process, columns, capacity=3)
        process = StatisticalChemistry(
            fitted.bound, solver, algorithm_mode=mode
        )
    if device == "numpy":
        process.execute(state, duration)
        result = state
    else:
        owner = (
            process.prepare(state, device=device, time_step=duration)
            if statistical
            else owner_for(state, process, device, duration)[0]
        )
        with owner as sim:
            sim.step()
            result = sim.snapshot()
    p = result.particles
    if statistical:
        _, p = StatisticalCondensationLayout.from_particles(
            p, quadrature="rank"
        )
    for b in range(2):
        masses = p.masses[b, p.population[b] > 0]
        products = masses[masses[:, 0].argsort()][:, [3, 1]]
        np.testing.assert_allclose(
            products, expected[b, :, None] * [0.75, 0.25], rtol=4e-8, atol=0
        )
        loss = initial[b] - result.gas.concentration[b, 1]
        np.testing.assert_allclose(
            loss, weights[b] @ products.sum(1), rtol=1e-12, atol=0
        )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_single_slot_restart(device):
    """Exercise serial Warp uptake and reject restart with a changed D."""
    state, record, columns, solver = _case(RADII[1:2])
    process = ResolvedChemistry(
        ReactionMechanism(record).bind_resolved(state, columns), solver
    )
    owner, registry = owner_for(state, process, device, 0.1)
    with owner as sim:
        if device.startswith("cuda"):
            sim.capture()
        sim.step()
        saved = sim.checkpoint()
        actual = sim.snapshot()
    process.execute(state, 0.1)
    np.testing.assert_allclose(
        actual.particles.masses, state.particles.masses, rtol=1e-12, atol=0
    )
    for row in record["reactions"]:
        row["rate"]["diffusion_m2_per_s"] = 2 * D
    changed = ResolvedChemistry(
        ReactionMechanism(record).bind_resolved(state, columns), solver
    )
    with pytest.raises(ValueError):
        changed.resume(saved, process_registry=registry)


@pytest.mark.cuda
def test_multiblock_gas_reduction():
    """The separate CUDA gas reduction must correct only the specified gas."""
    if not wp.is_cuda_available() or not wp.is_conditional_graph_supported():
        pytest.skip("multiblock CUDA unavailable")
    state, record, columns, solver = _case(np.resize(RADII, 1024))
    state.particles.population[:] = 1e6
    columns["particle:B"] = 2
    record["species"].update(
        {"gas:spare": {}, "particle:B": {"molar_mass_kg_per_mol": 0.02}}
    )
    record["reactions"].append(
        {
            "id": "other",
            "reactants": {"gas:spare": 1},
            "products": {"particle:B": 1},
            "rate": {"type": "reactive_uptake", "gamma": 0.01},
        }
    )
    process = ResolvedChemistry(
        ReactionMechanism(record).bind_resolved(state, columns), solver
    )
    with owner_for(state, process, "cuda:0", 0.2)[0] as sim:
        sim.step()
        actual = sim.snapshot()
    process.execute(state, 0.2)
    np.testing.assert_allclose(
        actual.gas.concentration, state.gas.concentration, rtol=5e-8, atol=0
    )
    np.testing.assert_allclose(
        actual.particles.masses, state.particles.masses, rtol=4e-8, atol=0
    )
