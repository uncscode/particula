"""G5f standalone wet collisions in the private NumPy Brownian proposal.

Only particles enter this pass. Gas and gross phase transfers remain with
the caller. The scalar oracle gets neither native radii nor transport data.
"""

from itertools import combinations
from math import cbrt, comb, fsum, pi

import numpy as np
import pytest
from particula import Aerosol
from particula.dynamics.coagulation.particle_resolved_step import (
    _super_droplet_brownian as brownian,
)
from particula.dynamics.coagulation.particle_resolved_step.tests.super_droplet_brownian_test import (
    _fuchs,
)
from particula.dynamics.coagulation.particle_resolved_step.tests.super_droplet_native_test import (
    _NoDraw,
)
from particula.gas import EnvironmentData, GasData
from particula.particles.particle_data import ParticleData

VOLUME = 4e-16  # m³ of air
STEP = 0.24 / 512  # s
DENSITY = (1400.0, 1800.0, 1200.0)  # kg/m³, A, B, condensate


def _wet(counts):
    """Alternate 10 nm cores and vary film kg independently of core type."""
    mass = np.zeros((len(counts), 3))
    for i in np.flatnonzero(counts):
        mass[i, i % 2] = DENSITY[i % 2] * (4 * pi / 3) * 1e-24
        mass[i, 2] = i * 1e-21
    return ParticleData(
        masses=mass[None],
        population=np.array([counts], dtype=float),
        density=np.array(DENSITY),
        charge=np.zeros((1, len(counts))),
        volume=np.array([VOLUME]),
        distribution_type="particle_resolved",
    )


def _probabilities(box):
    """All possible matches from additive volumes and scalar Fuchs rates."""
    weights = box.population[0]
    active = np.flatnonzero(weights)
    factor = comb(len(active), 2) / (len(active) // 2)
    radii, masses = {}, {}
    for i in active:
        row = box.masses[0, i]
        volume = fsum(m / rho for m, rho in zip(row, DENSITY, strict=True))
        radii[i] = cbrt(3 * volume / (4 * pi))
        masses[i] = fsum(row)
    return {
        (i, j): _fuchs(radii, masses, i, j, 293.0, 101325.0)
        * factor
        * max(weights[i], weights[j])
        * STEP
        / VOLUME
        for i, j in combinations(active, 2)
    }


class _Tickets(np.random.Generator):
    """Replay a supplied matching and one ticket per pair exactly once."""

    def __init__(self, order, draws):
        super().__init__(np.random.PCG64(0))
        self.order = np.array(order)
        self.draws = np.array(draws)

    def permutation(self, active):
        np.testing.assert_array_equal(active, np.sort(self.order))
        order, self.order = self.order, None
        return order

    def random(self, size):
        assert self.order is None and self.draws.shape == (size,)
        draws, self.draws = self.draws, None
        return draws


def _pass(box, rng, certificate="grouped", ceiling=1.0):
    return brownian._propose_brownian(
        box,
        rng=rng,
        temperature=293.0,
        pressure=101325.0,
        h=STEP,
        ceiling=ceiling,
        certificate=certificate,
    )


@pytest.mark.parametrize("certificate", ["global", "grouped"])
@pytest.mark.parametrize("tail", [0, 1])
def test_wet_rates_and_admission(certificate, tail):
    """Exercise each pair as the first match, with a hole and odd idle slot."""
    box = _wet([3, 2, 3, 0, 1, 7, 4, tail])
    active = np.flatnonzero(box.population)
    probabilities = _probabilities(box)
    # Identical dry A cores and counts at 0 and 2, same partner at 1.
    assert abs(probabilities[0, 1] / probabilities[1, 2] - 1) > 0.01
    for (i, j), p in probabilities.items():
        order = [i, j, *(k for k in active if k not in (i, j))]
        tickets = [0.99] * (len(active) // 2 - 1)
        for scale, accepted in [(1 - 1e-10, 1), (1 + 1e-10, 0)]:
            rng = _Tickets(order, [p * scale, *tickets])
            result = _pass(box, rng, certificate)
            assert rng.draws is None
            diag = result.diagnostics
            assert diag.probability_bound >= max(probabilities.values())
            assert diag.accepted == accepted
            assert diag.represented_loss == accepted * min(
                box.population[0, i], box.population[0, j]
            )


def test_film_refresh_and_strict_ticket():
    """Growth on one core changes both the decision and the safe step."""
    box = _wet([1, 1])
    old = _pass(box, _Tickets([0, 1], [0.99])).diagnostics
    box.masses[0, 0, 2] += 4e-20
    expected = _probabilities(box)[0, 1]
    assert expected > old.probability_bound
    with pytest.raises(ValueError, match="exceeds ceiling"):
        _pass(box, _NoDraw(np.random.PCG64(0)), ceiling=old.probability_bound)
    middle = (old.max_probability + expected) / 2
    wet = _pass(box, _Tickets([0, 1], [middle])).diagnostics
    assert wet.accepted == 1
    assert wet.max_probability == pytest.approx(expected, rel=2e-14, abs=0)
    p = wet.max_probability
    for ticket, count in [
        (np.nextafter(p, 0), 1),
        (p, 0),
        (np.nextafter(p, 1), 0),
    ]:
        assert (
            _pass(box, _Tickets([0, 1], [ticket])).diagnostics.accepted == count
        )


def test_wet_products_and_second_pass():
    """Unequal collection, odd split and exhaustion debit ten members."""
    box = _wet([5, 2, 0, 7, 7, 1, 1])
    before = box.copy()
    result = _pass(box, _Tickets([1, 0, 4, 3, 6, 5], [0.0] * 3))
    after, diag = result.particle, result.diagnostics
    np.testing.assert_array_equal(box.masses, before.masses)
    np.testing.assert_array_equal(box.population, before.population)
    assert (diag.accepted, diag.splits, diag.freed) == (3, 2, 1)
    assert diag.represented_loss == 10
    np.testing.assert_array_equal(after.population[0], [3, 2, 0, 3, 4, 0, 1])
    expected = before.masses[0].copy()
    expected[1] += expected[0]
    expected[3:5] = expected[3] + expected[4]
    expected[6] += expected[5]
    expected[5] = 0
    np.testing.assert_array_equal(after.masses[0], expected)
    np.testing.assert_array_equal(after.charge, before.charge)
    np.testing.assert_allclose(
        after.population[0] @ after.masses[0],
        before.population[0] @ before.masses[0],
        rtol=2e-15,
        atol=0,
    )
    rates = _probabilities(after)
    second = _pass(after, _Tickets([1, 3, 4, 6, 0], [0.99, 0.99]))
    assert second.diagnostics.max_probability == pytest.approx(
        max(rates[1, 3], rates[4, 6]), rel=2e-14, abs=0
    )
    assert second.diagnostics.probability_bound >= max(rates.values())


def test_chamber_coagulation_alone():
    """Replay one A+B merger in the four-member reference chamber."""
    box = _wet([1] * 4)
    box.masses[0, :, 2] = 1e-21
    initial = np.array([[1e-6, 4e-7]])
    chamber = Aerosol(
        particles=box,
        gas=GasData(
            name=["inert", "C"],
            molar_mass=np.array([0.028, 0.150]),
            concentration=initial.copy(),
            partitioning=np.array([False, True]),
        ),
        environment=EnvironmentData(
            temperature=[293.0],
            pressure=[101325.0],
            saturation_ratio=[[0.0, 1.0]],
        ),
    )
    p = _probabilities(box)[0, 1]
    proposal = _pass(chamber.particles, _Tickets([0, 1, 2, 3], [p / 2, 2 * p]))
    assert proposal.diagnostics.max_probability == pytest.approx(
        p, rel=2e-14, abs=0
    )
    assert proposal.diagnostics.represented_loss == 1
    np.testing.assert_array_equal(proposal.particle.population[0], [0, 1, 1, 1])
    np.testing.assert_array_equal(
        proposal.particle.masses[0, 1], box.masses[0, 0] + box.masses[0, 1]
    )
    np.testing.assert_array_equal(chamber.gas.concentration, initial)
