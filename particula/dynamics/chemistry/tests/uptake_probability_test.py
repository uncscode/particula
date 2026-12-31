"""Probability budgets for competing reactive uptake channels."""

from fractions import Fraction
from itertools import permutations
from math import ulp

import numpy as np
import pytest
from particula import Aerosol
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.resolved import _BoxKinetics
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData
from scipy.constants import R


def _channels(probabilities, diffusion):
    """Give each channel a distinct product and leave the core unmapped."""
    state = Aerosol(
        particles=ParticleData(
            masses=np.array([[[1e-18] + [0.0] * 5]]),
            population=np.array([[1e8]]),
            charge=np.zeros((1, 1)),
            density=np.full(6, 1000.0),
            volume=np.array([0.5]),
            distribution_type="particle_resolved",
        ),
        gas=GasData(
            ["Y", "X"],
            np.array([0.04, 0.04]),
            np.array([[1e-7, 1e-6]]),
            np.zeros(2, bool),
        ),
        environment=EnvironmentData(
            temperature=np.array([298.0]),
            pressure=np.array([101325.0]),
            saturation_ratio=np.zeros((1, 2)),
        ),
    )
    columns = {f"particle:P{i}": i + 1 for i in range(5)}
    species = {
        name: {"molar_mass_kg_per_mol": 0.04, "elements": {"X": 1}}
        for name in columns
    }
    species["gas:X"] = {"elements": {"X": 1}}
    rows = []
    for i, gamma in enumerate(probabilities):
        rate = {"type": "reactive_uptake", "gamma": gamma}
        if diffusion:
            rate["diffusion_m2_per_s"] = diffusion
        rows.append(
            {
                "id": f"r{i}",
                "reactants": {"gas:X": 1},
                "products": {f"particle:P{i}": 1},
                "rate": rate,
            }
        )
    record = {
        "version": 2,
        "basis": "mol/m^3-phase",
        "species": species,
        "reactions": rows,
    }
    return state, record, columns


def _permuted_mechanisms(record):
    for rows in permutations(record["reactions"]):
        yield ReactionMechanism.from_dict({**record, "reactions": list(rows)})


@pytest.mark.parametrize("diffusion", [None, 1e-5])
@pytest.mark.parametrize("last", [0.09, 0.1])
def test_permuted_uptake_rates(diffusion, last):
    """Every row order keeps the same gas sink and product-specific gains."""
    probabilities = [0.2, 0.1, 0.3, 0.3, last]
    total = float(sum(map(Fraction, probabilities)))
    state, record, columns = _channels(probabilities, diffusion)
    volume = 1e-18 / 1000
    radius = np.cbrt(3 * volume / (4 * np.pi))
    speed = np.sqrt(8 * R * 298 / (np.pi * 0.04))
    collisions = np.pi * radius**2 * speed * (1e-6 / 0.04)
    if diffusion:
        kn = 3 * diffusion / (speed * radius)
        collisions /= 1 + total * (0.75 + 0.283 * kn) / (kn * (1 + kn))
    gains = np.array(probabilities) * collisions / volume
    sink = total * collisions * (1e8 / 0.5)
    expected = ((0.0, 0.0), (diffusion, total)) if diffusion else ()
    for mechanism in _permuted_mechanisms(record):
        bound = mechanism.bind_resolved(state, columns)
        assert bound.transport == expected
        kinetics = _BoxKinetics(bound, state)
        np.testing.assert_allclose(
            kinetics.rate(0, kinetics.initial),
            np.r_[0.0, -sink, 0.0, gains],
            rtol=1e-13,
            atol=0,
        )


@pytest.mark.parametrize("diffusion", [None, 1e-5])
@pytest.mark.parametrize(
    "probabilities",
    [[1.0] + [ulp(1.0) / 4] * 4, [0.2, 0.1, 0.3, 0.3, 0.11]],
)
def test_excess_uptake_rejected_in_every_order(diffusion, probabilities):
    """Reject even a one-ulp excess without applying a tolerance."""
    assert sum(map(Fraction, probabilities)) > 1
    state, record, columns = _channels(probabilities, diffusion)
    for mechanism in _permuted_mechanisms(record):
        with pytest.raises(ValueError, match="uptake probabilities exceed one"):
            mechanism.bind_resolved(state, columns)


def test_independent_uptake_sources():
    """Interleaved gases can exceed one together, each with its own D."""
    state, record, columns = _channels([0.2, 0.5, 0.3, 0.25, 0.5], 1e-5)
    record["species"]["gas:Y"] = {"elements": {"X": 1}}
    for row in record["reactions"][1::2]:
        row["reactants"] = {"gas:Y": 1}
        row["rate"]["diffusion_m2_per_s"] = 2e-5
    bound = ReactionMechanism.from_dict(record).bind_resolved(state, columns)
    assert bound.sources == (1, 0, 1, 0, 1)
    assert bound.transport == ((2e-5, 0.75), (1e-5, 1.0))
