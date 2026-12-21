"""Closed gas inputs and independent SI references for the native assessment.

The synthetic controls follow the native gas qualification study. The two
offline catalog selections use the published molecular coefficients, never
a rate or stoichiometric matrix evaluated by the process under test.
"""

import json
import math
from dataclasses import dataclass

import numpy as np
from particula import Aerosol
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.catalog import ChemistryCatalog
from particula.dynamics.chemistry.catalog.closed_box import bind_closed_box
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData
from particula.util.constants import GAS_CONSTANT
from scripts import audit_chemistry_catalog as audit
from scripts.assess_chemical_catalog import CHANNELS
from scripts.catalog_box_checks import COMPONENT_RTOL, MASSES
from scripts.catalog_singleton_checks import _scenario

LOCKS = {
    "waccm": "147f2d1d8985d75831332f750f1f9de3a3bd79084d19632e6f053c4c80cbc5b0",
    "mcm": "ef81393e3c7fdbf04a0c2b44376475924aab368e1fe9ebe9982fd695f74b1894",
}
NET = np.array([-1, -1, 1, 1])  # NO, O3, NO2, O2
SCALE = 6.02214076e17  # molecule/cm³ per mol/m³


@dataclass(frozen=True)
class Fixture:
    """Reference arrays use time, box and named active species, in mol/m³."""

    name: str
    state: Aerosol
    process: GasChemistry
    step: float
    names: tuple
    masses: np.ndarray
    initial: np.ndarray
    expected: dict
    rtol: float
    atol: float
    source: dict | None = None


def _permute(state):
    """Move the inert lane and reverse the reacting columns before binding."""
    gas = state.gas
    gas.name = gas.name[::-1]
    gas.molar_mass = gas.molar_mass[::-1].copy()
    gas.partitioning = gas.partitioning[::-1].copy()
    gas.concentration = gas.concentration[:, ::-1].copy()


def _particles():
    return ParticleData(
        masses=np.full((2, 1, 1), 1e-18),
        population=np.ones((2, 1)),
        charge=np.zeros((2, 1)),
        density=np.array([1000.0]),
        volume=np.array([1.0, 2.0]),
        distribution_type="particle_resolved",
    )


def chamber():
    """Freeze the native chamber inputs without importing the CUDA example."""
    return Aerosol(
        particles=_particles(),
        gas=GasData(
            ["inert", "precursor", "product"],
            np.array([0.029, 0.1, 0.1]),
            np.array([[1e-6, 2e-9, 0.0], [1e-6, 5e-9, 0.0]]),
            np.zeros(3, dtype=bool),
        ),
        environment=EnvironmentData(
            temperature=np.array([298.15, 288.15]),
            pressure=np.full(2, 101325.0),
            saturation_ratio=np.zeros((2, 3)),
        ),
    )


def decay(reverse):
    """Take only the closed conversion from the chamber example."""
    state = chamber()
    mechanism = ReactionMechanism(
        dict(
            version=1,
            basis="mol/m^3-air",
            species={"gas:A": {}, "gas:B": {}},
            reactions=[
                dict(
                    id="conversion",
                    reactants={"gas:A": 1},
                    products={"gas:B": 1},
                    rate=dict(type="constant", k=0.3, units="1/s"),
                )
            ],
        )
    )
    if reverse:
        _permute(state)
    bound = mechanism.bind(
        state.gas, {"gas:A": "precursor", "gas:B": "product"}
    )
    initial = np.array([[2e-8, 0], [5e-8, 0]])
    times = np.arange(1, 5)[:, None] * 0.25
    remaining = initial[:, 0] * np.exp(-0.3 * times)
    return Fixture(
        "decay",
        state,
        GasChemistry(bound, ChemistrySolver(rtol=1e-11, atol=1e-22)),
        0.25,
        ("precursor", "product"),
        np.array([0.1, 0.1]),
        initial,
        {"exponential": np.stack((remaining, initial[:, 0] - remaining), -1)},
        2e-9,
        1e-20 / 0.1,
    )


def conversion(method, reverse):
    """Reproduce the two-temperature A + B → C adapter test."""
    masses = np.array([0.01, 0.02, 0.03])
    initial = np.array([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0]])
    temperature = np.array([298.0, 318.0])
    state = Aerosol(
        particles=_particles(),
        gas=GasData(
            ["A", "B", "C", "inert"],
            np.append(masses, 0.04),
            np.array([[0.01, 0.02, 0, 4e-4], [0.02, 0.04, 0, 8e-4]]),
            np.zeros(4, bool),
        ),
        environment=EnvironmentData(
            temperature=temperature,
            pressure=np.full(2, 101325.0),
            saturation_ratio=np.zeros((2, 4)),
        ),
    )
    if reverse:
        _permute(state)
    mechanism = ReactionMechanism(
        dict(
            version=1,
            basis="mol/m^3-air",
            species={"gas:A": {}, "gas:B": {}, "gas:C": {}},
            reactions=[
                dict(
                    id="combine",
                    reactants={"gas:A": 1, "gas:B": 1},
                    products={"gas:C": 1},
                    rate=dict(
                        type="arrhenius",
                        A=2,
                        b=1,
                        Ea_J_per_mol=1000,
                        T_ref_K=298,
                        units="m^3/mol/s",
                    ),
                )
            ],
        )
    )
    solver = ChemistrySolver(method=method, rtol=1e-8, atol=1e-14, max_step=10)
    k = 2 * temperature / 298 * np.exp(-1000 / (GAS_CONSTANT * temperature))
    times = np.arange(1, 5)[:, None] * 0.25
    c = initial[:, 0]
    y = c / (1 + k * c * times)
    return Fixture(
        "conversion",
        state,
        GasChemistry(mechanism.bind(state.gas), solver),
        0.25,
        ("A", "B", "C"),
        masses,
        initial,
        {"bimolecular": np.stack((y, y, c - y), -1)},
        1e-7,
        1e-13,
    )


def selections(work):
    """Rebuild two singleton locks offline, checking the oxygen policy."""
    catalog = ChemistryCatalog(work / "catalog")
    snapshots = audit._install(catalog, work / "assets")
    for key, digest in LOCKS.items():
        rid = snapshots[key]["id"] + "/" + CHANNELS[key][0]
        path = work / f"{key}.lock.json"
        catalog.export([rid], path, target="lock", close_oxygen=key == "mcm")
        lock = json.loads(path.read_bytes())
        if lock["sha256"] != digest or lock["close_oxygen"] != (key == "mcm"):
            raise ValueError(f"unexpected selection for {rid}")
        yield key, path


def titration(key, path, trace, reverse, steps):
    """Preserve the original one-step inputs and split the same interval."""
    lock = json.loads(path.read_bytes())
    (record,) = lock["reactions"]
    data, _ = _scenario(record, LOCKS[key])
    _, a, activation = CHANNELS[key]
    k = a * math.exp(-activation / 298)
    if trace:
        duration = 0.1 / (k * 1e10)
        c = 1e10 / SCALE
        solver = ChemistrySolver(
            rtol=1e-9,
            atol=1e-22,
            first_step=duration / 10,
            max_step=duration,
            max_trials=2000,
        )
    else:
        duration, c = 60.0, 1e-6
        data.update(
            units="mol/m^3",
            pressure_Pa=95000,
            duration_s=duration,
            provenance="Isolated NO titration, CIAAW 2024 abridged masses",
            columns=[
                dict(
                    name=n,
                    initial=c if n in ("NO", "O3", "N2") else 0,
                    molar_mass_kg_per_mol=m,
                    saturation_ratio=0,
                )
                for n, m in (MASSES | {"N2": 0.028014}).items()
            ],
        )
        solver = ChemistrySolver(rtol=1e-8, atol=1e-16)
    if reverse:
        data["columns"].reverse()
    box = bind_closed_box(lock_path=path, inputs=data)
    np.testing.assert_equal(box.duration_s, duration)
    step = duration / steps
    times = np.arange(1, steps + 1)[:, None, None] * step
    initial = np.array([[c, c, 0.0, 0.0]])
    extent = c - c / (1 + k * SCALE * c * times)
    return Fixture(
        f"{key}-{'trace' if trace else 'guide'}",
        box.aerosol(3.0 if reverse else 0.25),
        GasChemistry(box.bound, solver),
        step,
        tuple(MASSES),
        np.array(list(MASSES.values())),
        initial,
        {"bimolecular": initial + extent * NET},
        COMPONENT_RTOL,
        0.0,
        dict(
            id=record["id"],
            lock_sha256=LOCKS[key],
            inputs=data,
            close_oxygen=lock["close_oxygen"],
            molecular_k=k,
        ),
    )
