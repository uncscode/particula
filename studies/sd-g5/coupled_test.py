"""Deterministic limits and independent wet event oracles."""

from collections import Counter
from functools import partial
from math import exp, expm1, pi, sqrt
from pathlib import Path
from types import SimpleNamespace

import coupled
import numpy as np
import pytest
from coupled import simulate
from growth import Chamber, wet_flux
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad

VOLUME = 1e-12
A, B = (1, 0), (0, 1)
run = partial(
    simulate,
    tags=[A, B],
    unit_kg=[1e-18, 1e-18],
    film_kg=[0, 0],
    gas_kg_m3=[1e-6, 3],
    volume_m3=VOLUME,
    vapor_lane=0,
    times=[1.1],
    draws=[(1, 0)],
)


def test_dry_direct(monkeypatch):
    """Match individual and composition races when their channel orders agree."""
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "sd-g2"))
    import finite_box as dry

    # Only A shares the dry control's density. Three distinct sizes,
    # followed by the sole remaining pair, need no ticket permutation.
    tags = [A, (2, 0), (4, 0)]
    mass = 4 * pi / 3 * 1400 * 1e-24
    volume = 1e-15
    times = [0.01, 0.2, 1.0, 3.0]
    draws = [(0.6, 0.1), (1.0, 0.8)]
    thresholds = iter(z for z, _ in draws)
    rng = SimpleNamespace(
        exponential=lambda scale: next(thresholds) * scale,
        random=iter(u for _, u in draws).__next__,
    )
    expected = dry.simulate(Counter(tags), 1, volume, times, rng)
    frames = run(
        tags=tags,
        unit_kg=[mass, mass],
        volume_m3=volume,
        film_kg=[0] * 3,
        gas_kg_m3=[0, 3],
        times=times,
        draws=draws,
    )
    assert [Counter(f.tags) for f in frames if f.pair is None] == expected
    first, second = [f for f in frames if f.pair]
    rate = sum(dry.kernel(i, j) for i, j in [(1, 2), (1, 4), (2, 4)])
    assert_allclose(first.time_s, 0.6 * volume / rate, rtol=1e-12)
    assert first.tags == ((3, 0), (4, 0))
    assert_allclose(
        second.time_s - first.time_s, volume / dry.kernel(3, 4), rtol=1e-12
    )
    assert second.tags == ((7, 0),)
    for f in frames:
        assert f.uptake_kg == f.release_kg == 0
        assert_array_equal(f.film_kg, 0)
        assert_array_equal(f.gas_kg_m3, [0, 3])


def test_growth_only():
    """The zero kernel leaves the mapped vapor and both gross integrals intact."""
    gas = [3, 7e-7]
    expected = Chamber(np.diag([1e-18] * 2), VOLUME, 1).grow([0, 0], gas, 1)
    frames = run(
        times=[0.1, 1], gas_kg_m3=gas, vapor_lane=1, kernel=lambda *args: 0
    )
    assert len(frames) == 2
    end = frames[-1]
    assert end.tags == (A, B)
    assert end.gas_kg_m3[0] == 3
    assert end.uptake_kg > end.release_kg > 0
    assert_allclose(
        [*end.film_kg, *end.gas_kg_m3, end.uptake_kg, end.release_kg],
        expected,
        rtol=2e-7,
        atol=0,
    )


@pytest.mark.parametrize(
    "times, rtol", [(range(1, 31), 1e-11), (range(10, 61, 10), 1e-12)]
)
def test_observations_through_equilibrium(times, rtol):
    """Restarting nearly balanced fluxes must preserve the growth-only limit."""
    gas = [3, 7e-7]
    frames = run(
        times=times,
        gas_kg_m3=gas,
        vapor_lane=1,
        draws=[(100, 0.5)],
        growth_rtol=rtol,
    )
    assert [f.time_s for f in frames] == list(times)
    assert all(f.pair is None and f.tags == (A, B) for f in frames)
    end = frames[-1]
    box = Chamber(np.diag([1e-18] * 2), VOLUME, 1)
    single = box.grow([0, 0], gas, times[-1], rtol=rtol)
    assert_allclose([*end.film_kg, *end.gas_kg_m3], single[:-2], rtol=1e-9)
    assert_allclose([end.uptake_kg, end.release_kg], single[-2:], rtol=2e-7)


@pytest.mark.parametrize("tags", [(A,), (A, B)])
def test_equilibrium_start(tags):
    """At equilibrium a restart may move a reservoir by less than one ulp."""
    n = len(tags)
    box = Chamber(np.asarray(tags) * 1e-18, VOLUME, 1)
    relaxed = box.grow([0] * n, [3, 7e-7], 3600)
    film, gas = relaxed[:n], relaxed[n : n + 2]
    for times in (range(1, 31), [i / 10 for i in range(1, 101)]):
        frames = run(
            tags=tags,
            film_kg=film,
            gas_kg_m3=gas,
            vapor_lane=1,
            times=times,
            draws=[(100, 0.5)],
        )
        single = box.grow(film, gas, times[-1])
        assert [f.time_s for f in frames] == list(times)
        assert all(f.pair is None and f.tags == tags for f in frames)
        end = frames[-1]
        assert_allclose(
            [*end.film_kg, *end.gas_kg_m3], single[:-2], rtol=1e-12, atol=0
        )


def _direct_kernel(left, right):
    """Use the literal cube difference and dimensionless Fuchs denominator."""

    def terms(m):
        r = ((m[0] / 1400 + m[1] / 1800 + m[2] / 1200) * 3 / (4 * pi)) ** (
            1 / 3
        )
        thermal = 293 * 1.380649e-23
        kn = 6.502269421801076e-8 / r
        cc = 1 + 1.257 * kn + 0.4 * kn * exp(-1.1 / kn)
        d = thermal * cc / (6 * pi * 1.8126042751588682e-5 * r)
        speed = sqrt(8 * thermal / (pi * sum(m)))
        path = 8 * d / (pi * speed)
        g = ((2 * r + path) ** 3 - (4 * r * r + path**2) ** 1.5) / (
            6 * r * path
        ) - 2 * r
        return r, d, g, speed

    r, d, g, v = terms(left)
    s, e, h, u = terms(right)
    return (
        4
        * pi
        * (r + s)
        * (d + e)
        / (
            (r + s) / (r + s + sqrt(g * g + h * h))
            + 4 * (d + e) / ((r + s) * sqrt(v * v + u * u))
        )
    )


def test_wet_race():
    """Only the instantaneous wet CDF puts ticket 0.69 on pair (0,2)."""
    bare = [1e-18, 0, 0]
    other = [0, 1e-18, 0]

    def rates(t):
        coated = [1e-18, 0, t * 1e-17]
        return (
            np.array(
                [
                    _direct_kernel(coated, bare),
                    _direct_kernel(coated, other),
                    _direct_kernel(bare, other),
                ]
            )
            / VOLUME
        )

    def cdf(r):
        return sum(r[:2]) / sum(r)

    integrated = [
        quad(lambda t, k=k: rates(t)[k], 0, 1, epsabs=0, epsrel=1e-13)[0]
        for k in range(3)
    ]
    assert max(cdf(rates(0)), cdf(integrated)) < 0.69 < cdf(rates(1))
    product = [1e-18, 1e-18, 1e-17]
    after = _direct_kernel(product, bare) / VOLUME

    def coat_one(t, cores, film, vapor):
        if len(film) == 3:
            return np.array([1e-17, 0, 0])
        return np.zeros_like(film)

    before, first, second, end = run(
        tags=[A, A, B],
        film_kg=[0] * 3,
        gas_kg_m3=[3, 2e-5],
        vapor_lane=1,
        times=[0.5, 1.6],
        draws=[(sum(integrated), 0.69), (after * 0.4, 0)],
        flux=coat_one,
    )
    assert before.tags == (A, A, B)
    assert_allclose(before.film_kg, [5e-18, 0, 0], rtol=1e-12)
    assert first.pair == (0, 2) and first.tags == ((1, 1), A)
    assert second.pair == (0, 1) and second.tags == end.tags == ((2, 1),)
    assert_allclose([first.time_s, second.time_s], [1, 1.4], rtol=1e-11)
    for f in (first, second, end):
        assert_allclose(f.film_kg.sum(), 1e-17, rtol=1e-11)
        assert_allclose(f.gas_kg_m3, [3, 1e-5], rtol=1e-11)
        assert_allclose(f.uptake_kg, 1e-17, rtol=1e-11)
        assert f.release_kg == 0


def test_boundary_and_absolute_time():
    """Use H=t², two observations before a tie, then a fresh race."""
    frames = run(
        tags=[A, A, B],
        film_kg=[0] * 3,
        gas_kg_m3=[0, 3],
        times=[0.25, 0.5, 1, 1.5, 2],
        kernel=lambda t, x, y: VOLUME * 2 * t / 3,
        draws=[(1, 0.8), (1, 0)],
    )
    assert [f.time_s for f in frames] == [0.25, 0.5, 1, 1, 1.5, 2, 2]
    assert [f.pair for f in frames] == [
        None,
        None,
        (1, 2),
        None,
        None,
        (0, 1),
        None,
    ]
    assert [len(f.tags) for f in frames] == [3, 3, 2, 2, 2, 1, 1]


def test_selection_time():
    """The total stays at 2/s while the two A-B channels gain share."""
    before, jump, end = run(
        tags=[A, B, B],
        film_kg=[0] * 3,
        gas_kg_m3=[0, 3],
        times=[0.25, 1],
        kernel=lambda t, x, y: VOLUME * (t if x[0] else 2 * (1 - t)),
        draws=[(1.5, 0.3), (2, 0.5)],
    )
    # Ticket 0.3 selects B-B at 0.25 s and the first A-B at 0.75 s.
    assert before.pair is None and end.pair is None
    assert jump.time_s == pytest.approx(0.75, abs=1e-12)
    assert jump.pair == (0, 1)


def test_refine_clock():
    """Linear film growth makes the hazard exp(4t) with known integral."""
    errors = []
    for tol in (1e-4, 1e-7, 1e-13):
        event = run(
            flux=lambda t, c, m, v: np.full(len(m), 1e-19),
            kernel=lambda t, x, y: VOLUME * exp(4 * x[2] / 1e-19),
            draws=[(expm1(4) / 4, 0)],
            clock_rtol=tol,
        )[0]
        errors.append(abs(event.time_s - 1))
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 1e-12


def test_refine_growth():
    """A constant clock fixes the event while finite vapor decays as exp(-t)."""
    errors = []
    for tol in (1e-4, 1e-7, 1e-11):
        event = run(
            flux=lambda t, c, m, v: np.full(len(m), VOLUME * v / 2),
            kernel=lambda *args: VOLUME,
            growth_rtol=tol,
        )[0]
        assert abs(event.time_s - 1) < 1e-13
        errors.append(abs(event.gas_kg_m3[0] / 1e-6 - exp(-1)))
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 1e-11


def test_near_equilibrium():
    """Resolve opposing transfers that almost cancel, then grow the product."""
    cores = np.array([[1e-18, 0]] * 2)
    film = np.array([2e-18, 2.00002e-18])
    f0 = wet_flux(0, cores, film, 0)
    vapor = (-f0 / (wet_flux(0, cores, film, 1) - f0)).mean()
    gas = [vapor, 3]
    event, end = run(
        tags=[A, A],
        film_kg=film,
        gas_kg_m3=gas,
        times=[0.2],
        draws=[(6e-5, 0)],
    )
    # Before the jump each member exchanges in only one direction.
    # Compare against the separate film changes, without using U or E.
    before = Chamber(cores, VOLUME, 0).grow(film, gas, event.time_s, rtol=1e-12)
    for m, c in [(film, vapor), (before[:2], before[2])]:
        a, b = wet_flux(0, cores, m, c)
        assert a > 0 > b
    assert_allclose(
        [event.uptake_kg, -event.release_kg],
        before[:2] - film,
        rtol=1e-7,
        atol=0,
    )
    assert end.uptake_kg > event.uptake_kg
    assert end.release_kg == event.release_kg > 0
    assert event.release_kg > event.uptake_kg
    assert end.gas_kg_m3[0] < vapor < event.gas_kg_m3[0]
    assert_array_equal(film, [2e-18, 2.00002e-18])


def test_jump_at_reversal():
    """No release before the jump and no further uptake after the jump."""

    def reversal(t, cores, film, vapor):
        return (1 - 2 * t) * np.array([1] + [0] * (len(film) - 1))

    event, end = run(
        volume_m3=1,
        film_kg=[1, 1],
        gas_kg_m3=[2, 3],
        flux=reversal,
        kernel=lambda *args: 1,
        draws=[(0.5, 0)],
        times=[1],
    )
    assert event.release_kg == 0
    assert_allclose(event.uptake_kg, 0.25, rtol=1e-12)
    assert_allclose([end.uptake_kg, end.release_kg], [0.25, 0.25], rtol=1e-12)
    assert_allclose(end.film_kg, [2], rtol=1e-12)


def test_guards():
    """Reject missing tickets, unresolvable clocks, phase loss and overdraw."""
    with pytest.raises(ValueError, match="threshold"):
        run(draws=[])
    with pytest.raises(ValueError, match="uniform"):
        run(draws=[(1, 1)])
    with pytest.raises(RuntimeError, match="advance absolute time"):
        run(
            tags=[A, A, A],
            film_kg=[0] * 3,
            gas_kg_m3=[0, 3],
            kernel=lambda *args: VOLUME,
            times=[1000, 1001],
            draws=[(3000, 0), (1e-14, 0)],
        )
    with pytest.raises(ArithmeticError, match="budget"):
        run(gas_kg_m3=[3, 0], volume_m3=4, flux=lambda *args: np.full(2, 1e-18))
    with pytest.raises(ValueError, match="reservoirs"):
        run(flux=lambda *args: -np.ones(2))


def test_release_before_first_merge():
    """Rounding the merged film down must not mask a missing release."""
    with pytest.raises(ArithmeticError, match="budget"):
        run(
            film_kg=[1, np.nextafter(1.0, 2.0)],
            gas_kg_m3=[3, 0],
            volume_m3=4,
            vapor_lane=1,
            times=[0.1],
            draws=[(0.5, 0.5)],
            flux=lambda t, cores, film, vapor: np.full_like(film, -1e-18),
            kernel=lambda *args: 40,
        )


def test_cumulative_film_direction():
    """After balanced exchange, a net release must debit the films."""

    def exchange(t, cores, film, vapor):
        return np.array([1e-18 if t <= 1 else -1e-18, -1e-18])

    with pytest.raises(ArithmeticError, match="budget"):
        run(
            film_kg=[3, 3],
            gas_kg_m3=[3, 0],
            volume_m3=4,
            vapor_lane=1,
            times=[1, 2],
            flux=exchange,
            kernel=lambda *args: 0,
        )


def test_cumulative_vapor_check(monkeypatch):
    """Catch a small vapor discrepancy introduced after the flight checks."""
    flight = coupled._flight

    def corrupt_vapor(*args):
        time, values, bounds, pair, draw = flight(*args)
        values[-4] += 1e-10
        return time, values, bounds, pair, draw

    monkeypatch.setattr(coupled, "_flight", corrupt_vapor)
    with pytest.raises(ArithmeticError, match="budget"):
        run(
            volume_m3=1,
            gas_kg_m3=[32, 0],
            flux=lambda *args: np.zeros(2),
            kernel=lambda *args: 0,
        )


@pytest.mark.parametrize(
    "tags, film, error",
    [
        ((A, B), [1e-18, 1e-18], "number debit"),
        (((2, 0),), [2e-18], "Core imbalance"),
        (((1, 1),), [1e-18], "budget"),
    ],
)
def test_jump_audit(monkeypatch, tags, film, error):
    """A corrupted merge must fail before the next observation."""

    def corrupt_merge(*args):
        return tags, np.array(film), 0

    monkeypatch.setattr("coupled._merge", corrupt_merge)
    with pytest.raises(ArithmeticError, match=error):
        run(
            film_kg=[1e-18] * 2,
            flux=lambda *args: np.zeros(2),
            kernel=lambda *args: VOLUME,
        )
