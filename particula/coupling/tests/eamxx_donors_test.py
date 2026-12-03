"""Independent analytic and refined controls for the wet exchange."""

import numpy as np
import pytest
from particula.coupling.eamxx_donors import (
    chemistry,
    residence,
    share_water,
    water_demand,
    water_exchange,
    wet_geometry,
)
from particula.coupling.eamxx_split import SEED_MASS
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import brentq


@pytest.mark.parametrize("dt", [100, 50, 25])
def test_crossing(dt):
    """Cut the five known pressure exposures even across several faces."""
    faces = (80000 + 5 * np.array([0.0, 22, 47, 65, 81, 120])).reshape(1, 1, -1)
    pos = np.array([[2300.0, 400.0, 80025.0]])
    measured = np.zeros(5)
    # Passive B limit. Keep area fixed across calls by resetting the test seed.
    gas = np.ones((1, 1, 5))
    for _ in range(200 // dt):
        nxt = pos + [0, 0, 2.5 * dt]
        visits = residence(pos, nxt, faces, faces, dt)
        np.add.at(measured, visits[1], visits[2])
        _, gas, _, _ = chemistry(
            0 * gas,
            gas,
            np.ones_like(gas),
            np.array([SEED_MASS]),
            np.array([1e8]),
            visits,
            dt,
            0.012,
        )
        pos = nxt
    np.testing.assert_allclose(measured, [34, 50, 36, 32, 48], atol=1e-12)
    np.testing.assert_allclose(
        gas.ravel(), np.exp(-0.012 * measured), rtol=1e-14
    )


def test_moving_seam():
    """Halfway across the seam a changing face switches donor at t=75 s."""
    faces = np.array([[[0.0, 100.0, 300.0]], [[0.0, 225.0, 300.0]]])
    end_faces = faces.copy()
    end_faces[0, 0, 1] = 200.0
    pos = np.array([[49000.0, 0.0, 175.0]])
    ids, c, s = residence(pos, pos + [2000, 0, 0], faces, end_faces, 100.0)
    np.testing.assert_array_equal(ids, [0, 0, 0])
    np.testing.assert_array_equal(c, [2, 1, 0])
    np.testing.assert_allclose(s, [50, 25, 25])


@pytest.mark.parametrize("rate", [0.0, 0.001, 0.5])
@pytest.mark.parametrize("count", [[2e7, 8e7], [9e6, 3e7]])
def test_box(rate, count):
    """Compare two-gas evolution to a matrix exponential at unequal weights."""
    count = np.array(count)
    dry = SEED_MASS * np.array([1.0, 4.0])
    initial = np.array([4e-9, 1e-9, 0.0])
    beta = rate * np.sum(count * (dry / SEED_MASS) ** (2 / 3)) / 1e8
    mat = np.array([[-rate, 0, 0], [rate, -beta, 0], [0, beta, 0]])
    expected = expm(100 * mat) @ initial
    visits = (np.arange(2), np.zeros(2, int), np.full(2, 100.0))
    a, b, d, g = chemistry(
        initial[:1], initial[1:2], np.ones(1), dry, count, visits, 100.0, rate
    )
    np.testing.assert_allclose(
        [a[0], b[0], g[0]], expected, rtol=2e-13, atol=1e-28
    )
    np.testing.assert_allclose(count @ (d - dry), g[0], rtol=3e-14, atol=1e-28)
    _, _, permuted, _ = chemistry(
        initial[:1],
        initial[1:2],
        np.ones(1),
        dry[::-1],
        count[::-1],
        visits,
        100.0,
        rate,
    )
    np.testing.assert_allclose(permuted[::-1], d, rtol=2e-15)


def test_water_crossing():
    """Carry condensed liquid to a second donor, including lateral transport."""
    counts = np.array([1e8, 2e8])
    demand = np.array([2e-14, 4e-14])
    cell = np.zeros(2, int)
    air = np.array([1.0, 2.0])
    q0 = np.array([3e-6, 4e-6])
    accepted, cond = share_water(cell, counts, demand, q0 * air)
    liquid = accepted.copy()
    q1 = q0 - cond / air
    assert q1[0] == pytest.approx(0.0, abs=1e-20)
    accepted, evap = share_water(cell + 1, counts, -liquid, q1 * air)
    np.testing.assert_array_equal(liquid + accepted, 0.0)
    np.testing.assert_allclose(cond + evap, [3e-6, -3e-6])
    np.testing.assert_allclose((q1 - evap / air - q0) * air, -(cond + evap))
    np.testing.assert_allclose((cond + evap) * 2501000.0, [7.503, -7.503])
    # Removing vapor and heating has zero combined latent+sensible change.
    delta_t = (cond + evap) * 2501000.0 / (1004.64 * air)
    np.testing.assert_allclose(
        delta_t * air * 1004.64, (cond + evap) * 2501000.0
    )


def test_humidity_cycle():
    """Independent equilibrium roots at long holds and a stiff transient ODE."""
    dry = np.array([SEED_MASS])
    r0 = 1e-7
    t, p = 290.0, 9e4
    latent = 2501000.0
    from particula.dynamics.parcel import RV

    def equilibrium(g):
        return (
            (g**3 - 1)
            / (g**3 - 0.7)
            * np.exp(2 * 0.072 / (1000 * RV * t * r0 * g))
        )

    water = np.zeros(1)
    for rh in (0.8, 0.98, 0.8):
        for _ in range(3):
            water += water_demand(dry, water, rh, t, p, 100.0, latent)
        target = brentq(lambda g, target=rh: equilibrium(g) - target, 1, 7)
        np.testing.assert_allclose(
            wet_geometry(dry, water)[0] / r0, target, rtol=3e-7
        )
    np.testing.assert_array_equal(
        water_demand(dry, water, 1.01, t, p, 25.0, latent), 0.0
    )
    # Integrate the same continuum ODE independently in dimensionless r².
    from particula.gas.properties.thermal_conductivity import (
        get_thermal_conductivity,
    )

    es = 611.2 * np.exp(2.5e6 / RV * (1 / 273.15 - 1 / t))
    diffusion = 2.11e-5 * (t / 273.15) ** 1.94 * 101325 / p
    resistance = 1000 * (
        RV * t / (diffusion * es)
        + latent / (get_thermal_conductivity(t) * t) * (latent / (RV * t) - 1)
    )
    start = (wet_geometry(dry, water)[0] / r0) ** 2

    def rhs(time, y):
        return 2 * (0.98 - equilibrium(np.sqrt(y))) / (r0 * r0 * resistance)

    ref = solve_ivp(
        rhs, (0, 0.002), start, method="Radau", rtol=1e-10, atol=1e-13
    ).y[0, -1]
    err = []
    for n in (1, 4, 16, 64):
        state = water.copy()
        for _ in range(n):
            state += water_demand(dry, state, 0.98, t, p, 0.002 / n, latent)
        err.append(abs((wet_geometry(dry, state)[0][0] / r0) ** 2 - ref))
    assert np.all(np.diff(err) < 0) and err[-1] < err[0] / 20


def test_supersaturation_and_return():
    """After a saturated hold the next subsaturated donor can evaporate."""
    dry = np.array([SEED_MASS])
    count = np.array([1e8])
    water = dry.copy()
    q = np.array([0.1, 0.001])
    air = np.ones(2)
    visits = (np.array([0, 0]), np.array([0, 1]), np.array([4.0, 6.0]))
    new, net, flag = water_exchange(
        q,
        air * 290,
        air * 90000,
        air,
        dry,
        water,
        count,
        visits,
        2501000.0,
        1004.64,
    )
    assert flag == 4e8 and net[0] == 0 and net[1] < 0
    np.testing.assert_allclose(net.sum(), count @ (new - water))


def test_exhausted_donors_remain_nonnegative():
    """Rounding weighted accepted demands cannot overdraw a nearly dry cell."""
    rng = np.random.default_rng(12)
    for _ in range(50):
        cell = rng.integers(3, size=100)
        count = rng.uniform(1, 1000, 100)
        demand = rng.uniform(0.0001, 0.01, 100)
        available = rng.uniform(0.01, 0.1, 3)
        accepted, net = share_water(cell, count, demand, available)
        assert np.all(net <= available)
        np.testing.assert_allclose(net, available, rtol=4e-14)
        np.testing.assert_array_equal(net, np.bincount(cell, count * accepted))
