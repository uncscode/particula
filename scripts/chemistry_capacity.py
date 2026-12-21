"""Pinned closed gas batches and independent references for the cost study."""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from particula import Aerosol
from particula.dynamics.chemistry.catalog import ChemistryCatalog
from particula.dynamics.chemistry.catalog.closed_box import bind_closed_box
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData
from scipy.integrate import solve_ivp
from scripts import audit_chemistry_catalog as audit
from scripts.assess_numerical_methods import cases
from scripts.catalog_box_checks import BUDGET_RTOL, COMPONENT_RTOL, MASSES
from scripts.gas_chemistry_fixtures import SCALE, Fixture

LOCKS = {
    "waccm3": (
        "8db837b8428dbd6d4d8f2047a58f1b6e4c2f87e1e2ef0bc073fd36427fab90a6"
    ),
    "waccm4": (
        "f9ed7adae86204fab999aa71a0dd4c9b6aaf73318e45bc611f3d3a8ceae37dc8"
    ),
}
BOXES = (1, 4, 8)


def _network(name, gas):
    """Rebuild the offline lock and bind its mechanism to the batch."""
    labels = ["NO_O3", "NO_HO2", "OH_O3"]
    if name == "waccm4":
        labels.append("NO2_O3")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        catalog = ChemistryCatalog(root / "catalog")
        source = audit._install(catalog, root / "assets")["waccm"]["id"]
        path = root / "network.lock"
        catalog.export([source + "/" + r for r in labels], path, target="lock")
        lock = json.loads(path.read_bytes())
        if lock["sha256"] != LOCKS[name] or lock["close_oxygen"]:
            raise ValueError("unexpected WACCM selection")
        data = {
            "format": "particula.closed-gas-inputs/1",
            "provenance": "Closed WACCM batch, CIAAW 2024 abridged masses",
            "temperature_K": 298,
            "pressure_Pa": 95000,
            "duration_s": 20,
            "units": "kg/m^3",
            "columns": [
                dict(
                    name=n,
                    initial=float(c),
                    molar_mass_kg_per_mol=float(m),
                    saturation_ratio=0,
                )
                for n, c, m in zip(
                    gas.name, gas.concentration[0], gas.molar_mass, strict=True
                )
            ],
        }
        box = bind_closed_box(lock_path=path, inputs=data)
        return box.bound.mechanism.bind(gas)


def _rates(_time, y):
    """Evaluate molecular expressions independently in mol/m³/s at 298 K."""
    no, ozone, dioxide, _, ho2, oh = y[:6]
    a = 3e-12 * np.exp(-1500 / 298) * SCALE * no * ozone
    b = 3.3e-12 * np.exp(270 / 298) * SCALE * no * ho2
    c = 1.7e-12 * np.exp(-940 / 298) * SCALE * oh * ozone
    d = (
        1.2e-13 * np.exp(-2450 / 298) * SCALE * dioxide * ozone
        if len(y) == 7
        else 0
    )
    return [-a - b, -a - c - d, a + b - d, a + c + d, c - b, b - c, d][: len(y)]


def _references(initial, stiff):
    """Solve at all four observation times, checking two reference methods."""
    atol: float | list[float]
    if stiff:
        rhs = next(c["rate"] for c in cases() if c["name"] == "robertson")
        rtol, atol = 1e-11, [1e-14, 1e-17, 1e-14]
        agreement = (1e-8, 1e-14)
    else:
        rhs = _rates
        rtol, atol = 1e-12, 1e-26
        agreement = (2e-9, 1e-23)
    times = np.arange(1, 5) * (0.0025 if stiff else 5.0)
    refs = {}
    for method in ("Radau", "BDF"):
        results = []
        for start in initial:
            sol = solve_ivp(
                rhs,
                (0, times[-1]),
                start,
                method=method,
                t_eval=times,
                rtol=rtol,
                atol=atol,
            )
            if not sol.success:
                raise RuntimeError(sol.message)
            results.append(sol.y.T)
        refs[method] = np.stack(results, axis=1)
    np.testing.assert_allclose(
        refs["Radau"], refs["BDF"], rtol=agreement[0], atol=agreement[1]
    )
    return refs


def network(name, boxes):
    """Combine shared sinks, evolving radicals and optionally NO₃ formation."""
    masses = MASSES | {"HO2": 0.033006, "OH": 0.017007}
    if name == "waccm4":
        masses["NO3"] = 0.062004
    scale = np.linspace(0.5, 1.5, boxes) if boxes > 1 else np.ones(1)
    initial = np.zeros((boxes, len(masses)))
    initial[:, [0, 1, 4]] = scale[:, None] * [1e-8, 1e-6, 1e-10]
    # Store the tracer first to make the active map nontrivial.
    weights = np.array(list(masses.values()))
    gas = GasData(
        ["N2", *masses],
        np.append(0.028014, weights),
        np.column_stack((np.full(boxes, 2e-6 * 0.028014), initial * weights)),
        np.zeros(1 + len(masses), bool),
    )
    state = Aerosol(
        particles=ParticleData(
            masses=np.full((boxes, 1, 1), 1e-18),
            population=np.ones((boxes, 1)),
            density=np.array([1000.0]),
            charge=np.zeros((boxes, 1)),
            volume=np.linspace(0.25, 3, boxes),
            distribution_type="particle_resolved",
        ),
        gas=gas,
        environment=EnvironmentData(
            temperature=np.full(boxes, 298.0),
            pressure=np.full(boxes, 95000.0),
            saturation_ratio=np.zeros_like(gas.concentration),
        ),
    )
    solver = ChemistrySolver(rtol=1e-10, atol=1e-24)
    return Fixture(
        name,
        state,
        GasChemistry(_network(name, gas), solver),
        5.0,
        tuple(masses),
        weights,
        initial,
        _references(initial, False),
        COMPONENT_RTOL,
        0.0,
    )


def robertson(state, process, amounts):
    """Vary air volume and tighten the stiff batch solver controls."""
    state.particles.volume[:] = np.linspace(0.25, 3, len(amounts))
    solver = replace(process.solver, rtol=1e-8, atol=1e-14)
    initial = np.column_stack((amounts, np.zeros((len(amounts), 2))))
    return Fixture(
        "robertson",
        state,
        GasChemistry(process.bound, solver),
        0.0025,
        ("A", "B", "C"),
        np.full(3, 0.1),
        initial,
        _references(initial, True),
        2e-6,
        1e-12,
    )


def check_elements(case, record):
    """Reconstruct closed H, N and O without the inert nitrogen reservoir."""
    atoms = {
        "H": [0, 0, 0, 0, 1, 1, 0],
        "N": [1, 0, 1, 0, 0, 0, 1],
        "O": [1, 3, 2, 2, 2, 1, 3],
    }
    for element, weights in atoms.items():
        factors = weights[: len(case.names)]
        start = case.initial @ factors
        end = np.asarray(record["mol_m3"]) @ factors
        for unit, scale in (("m3", 1), ("box", case.state.particles.volume)):
            expected = np.broadcast_to(start * scale, end.shape)
            np.testing.assert_allclose(
                end * scale, expected, rtol=BUDGET_RTOL, atol=0
            )
            record["closed_residual"][f"{element}_mol_{unit}"] = (
                end * scale - expected
            ).tolist()
