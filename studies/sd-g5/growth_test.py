"""Independent exchange, inventory and admissibility checks."""

from math import exp, pi, sqrt
from types import SimpleNamespace

import numpy as np
import pytest
from growth import Chamber, wet_flux
from numpy.testing import assert_allclose, assert_array_equal

CORES = np.diag([1e-18, 1e-18])


@pytest.mark.parametrize("volume", [0.25, 4.0])
def test_finite_sink(volume):
    """Twelve e-folds expose an extra volume division or stale vapor."""
    box = Chamber(CORES, volume, 0)

    def sink(t, cores, condensate, vapor):
        return np.array([0.25, 0.75]) * vapor

    # k1 + k2 = 1 m³/s. Each receives k_i / sum(k) of the lost gas.
    vapor = 2e-18
    remaining = vapor * exp(-12)
    loss = volume * (vapor - remaining)
    errors = []
    for tol in (1e-4, 1e-7, 1e-11):
        end = box.grow([0, 0], [vapor, 3], 12 * volume, flux=sink, rtol=tol)
        assert end[2] > 0
        errors.append(abs(end[2] / remaining - 1))
    assert errors[2] < errors[1] < errors[0]
    assert_allclose(
        end, [loss / 4, 3 * loss / 4, remaining, 3, loss, 0], rtol=2e-9, atol=0
    )


def test_reversal_and_opposing_fluxes():
    """A member with zero net change both takes up and releases 0.25 kg."""

    def reversal(t, cores, condensate, vapor):
        return np.array([1 - 2 * t, -0.5])

    end = Chamber(CORES, 1, 0).grow([1, 1], [2, 3], 1, flux=reversal)
    assert_allclose(end, [1, 0.5, 2.5, 3, 0.25, 0.75], rtol=2e-8, atol=0)


def test_wet_flux():
    """Compute pressure-driven rates for identical cores with different films."""
    gas_constant = 8.31446261815324
    thermal = gas_constant * 293
    vapor = 2e-7
    cores = np.array([[1e-18, 1e-18]] * 2)
    films = np.array([0, 3e-18])
    expected = []
    for film in films:
        volume = 1e-18 / 1400 + 1e-18 / 1800 + film / 1200
        radius = (volume / (4 * pi / 3)) ** (1 / 3)
        # The core's mean molar mass differs from the condensate's.
        x = film / (film + 0.150 * 1.5e-17)
        surface_pa = 0.01 * x * exp(0.07 * 0.15 / (1200 * thermal * radius))
        delta_pa = vapor * thermal / 0.15 - surface_pa
        path = (
            2
            * 1.8126042751588682e-5
            / (101325 * sqrt(8 * 0.15 / (pi * thermal)))
        )
        kn = path / radius
        resistance = 1 + kn * (kn + 0.533) / (0.75 * (1 + kn))
        expected.append(
            4 * pi * radius * 7e-6 * delta_pa * 0.15 / (thermal * resistance)
        )
    assert expected[0] > 0 > expected[1]
    assert_allclose(
        wet_flux(0, cores, films, vapor), expected, rtol=1e-13, atol=0
    )


@pytest.mark.parametrize("films, vapor", [([0, 0], 7e-7), ([1e-18, 2e-18], 0)])
def test_physical_exchange(films, vapor):
    """Resolve wet redistribution, permuted lanes and both phase budgets."""
    volume = 1e-12
    gas = np.array([vapor, 3.0])
    box = Chamber(CORES, volume, 0)
    end = box.grow(films, gas, 1)
    swapped = Chamber(CORES, volume, 1).grow(films, gas[::-1], 1, rtol=1e-12)
    assert_allclose(end, swapped[[0, 1, 3, 2, 4, 5]], rtol=2e-7, atol=0)
    assert end[3] == swapped[2] == 3
    assert_array_equal(gas, [vapor, 3])
    assert_array_equal(box.cores_kg, np.diag([1e-18, 1e-18]))
    assert (end > 0).all()
    net = end[-2] - end[-1]
    assert (net > 0) == (vapor > 0)
    assert_allclose((end[:2] - films).sum(), net, rtol=1e-13, atol=0)
    assert_allclose(volume * (vapor - end[2]), net, rtol=1e-13, atol=0)


def test_zero_exchange():
    """Bare cores survive an empty reservoir and remain available for uptake."""
    box = Chamber(CORES, 4, 1)
    assert_array_equal(box.grow([0, 0], [3, 0], 1), [0, 0, 3, 0, 0, 0])
    assert (box.rhs(0, np.array([0, 0, 3, 1e-7, 0, 0]))[:2] > 0).all()


def test_long_relaxation():
    """The README box approaches a shared surface vapor concentration."""
    box = Chamber(CORES, 1e-12, 1)
    end = box.grow([0, 0], [3, 7e-7], 1000)
    assert end[2] == 3
    assert end[-2] > end[-1] > 0
    assert_allclose(end[:2].sum() + 1e-12 * end[3], 7e-19, rtol=1e-12, atol=0)
    assert max(abs(wet_flux(0, CORES, end[:2], end[3]))) < 1e-27


def test_near_equilibrium():
    """Tiny uptake is measurable even when reservoir rounding dominates."""
    box = Chamber(CORES[:1], 1e-12, 1)
    film = np.array([2e-18])
    # Flux is affine in c at fixed film mass. Find its zero.
    f0 = wet_flux(0, CORES[:1], film, 0)[0]
    equilibrium = -f0 / (wet_flux(0, CORES[:1], film, 1)[0] - f0)
    vapor = equilibrium * (1 + 1e-12)
    mass, inert, gas, uptake, release = box.grow(film, [3, vapor], 1)
    assert inert == 3
    assert mass > film[0] and gas < vapor
    assert uptake > release >= 0
    assert_allclose(mass - film[0], uptake - release, rtol=0.005, atol=0)
    assert_allclose(1e-12 * (vapor - gas), uptake - release, rtol=0.005, atol=0)


def test_invalid_states():
    """Reject invalid mapping, input and overdraw without clipping."""
    with pytest.raises(ValueError, match="vapor lane"):
        Chamber(CORES, 1, -1)
    with pytest.raises(ValueError, match="without a core"):
        Chamber([[0, 0]], 1, 0)
    box = Chamber(CORES, 1, 0)
    with pytest.raises(ValueError, match="reservoirs"):
        box.rhs(0, np.array([0, 0, -1, 3, 0, 0]))
    with pytest.raises(ValueError, match="reservoirs"):
        box.grow([0, 0], [0, np.nan], 1)
    with pytest.raises(ValueError, match="reservoirs"):
        box.grow([0, 0], [1, 0], 1, flux=lambda *args: np.ones(2))
    with pytest.raises(ValueError, match="reservoirs"):
        box.grow([0, 0], [1, 0], 1, flux=lambda *args: -np.ones(2))


def test_growth_state_width():
    """An extra integrated quantity must stay outside the growth slice."""
    box = Chamber(CORES, 1, 0)
    with pytest.raises(ValueError, match="state"):
        box.rhs(0, np.ones(7), lambda t, cores, m, c: np.ones_like(m))


def test_unresolved_exchange():
    """Refuse unresolved debits on either side of the exchange."""
    box = Chamber(CORES, 4, 0)
    with pytest.raises(ArithmeticError, match="budget"):
        box.grow([0, 0], [3, 0], 1, flux=lambda *args: np.full(2, 1e-18))
    with pytest.raises(ArithmeticError, match="budget"):
        box.grow([3, 3], [0, 3], 1, flux=lambda *args: np.full(2, -1e-18))


def test_budget_resolution(monkeypatch):
    """Bracket the 1e-9 kg allowance for 1 kg of gross uptake."""
    box = Chamber(CORES, 1, 0)
    history = np.zeros((6, 2))
    history[2, 0] = 32
    history[0, 1] = history[-2, 1] = 1
    result = SimpleNamespace(success=True, y=history)
    monkeypatch.setattr("growth.solve_ivp", lambda *a, **kw: result)
    # Half an ulp at 31 kg is below 2e-15 kg. Inflating the rounding
    # allowance a millionfold would hide the second mismatch.
    history[2, 1] = 31 + 0.5e-9
    box.grow([0, 0], [32, 0], 1)
    history[2, 1] = 31 + 2e-9
    with pytest.raises(ArithmeticError, match="budget"):
        box.grow([0, 0], [32, 0], 1)


def test_solver_guards(monkeypatch):
    """Refuse failed solves, negative accepted states or decreasing totals."""
    result = SimpleNamespace(success=False, message="step failed")
    monkeypatch.setattr("growth.solve_ivp", lambda *a, **kw: result)
    box = Chamber(CORES, 1, 0)
    with pytest.raises(RuntimeError, match="step failed"):
        box.grow([0, 0], [3, 0], 1)
    result.success = True
    result.y = np.zeros((6, 3))
    result.y[2] = [3, -1, 3]
    with pytest.raises(ValueError, match="reservoirs"):
        box.grow([0, 0], [3, 0], 1)
    result.y[2] = 3
    result.y[-1] = [0, 1, 0]
    with pytest.raises(ArithmeticError, match="decreased"):
        box.grow([0, 0], [3, 0], 1)
    # Both phases change in the right direction, but vapor loses too little.
    result.y[-1] = 0
    result.y[0, -1] = result.y[-2, -1] = 1
    result.y[2, -1] = 2.1
    with pytest.raises(ArithmeticError, match="budget"):
        box.grow([0, 0], [3, 0], 1)
