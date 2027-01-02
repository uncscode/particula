"""Kessler mass budgets, numerical boundaries and method selection."""

from itertools import combinations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from particula import citations
from particula.dynamics.bulk.factory import BulkMicrophysicsFactory
from particula.dynamics.bulk.strategy import KesslerStrategy
from particula.particles.bulk_particle_data import BulkLayout, BulkParticleData

CLOUD = ("mass", "cloud")
RAIN = ("mass", "rain")
RULES = ("wrf461", "forward_euler")


def _boxes(qc=(0.002, 0.0009), qr=(0.0005, 0.0)):
    return BulkParticleData(
        BulkLayout.for_profile("kessler1969"),
        volume=np.array([0.25, 4.0]),
        dry_air_mass=np.array([0.3, 4.2]),
        values={CLOUD: np.array(qc), RAIN: np.array(qr)},
    )


def _storage(state):
    return (state.volume, state.dry_air_mass, *state.values.values())


def _assert_unchanged(state, original):
    for current, before in zip(
        _storage(state), _storage(original), strict=True
    ):
        np.testing.assert_array_equal(current, before)


@pytest.mark.parametrize("rule", RULES)
def test_collection(rule):
    """Both signed fields match scalar equations without scaling by volume."""
    scheme = KesslerStrategy(rule)
    state = _boxes((0.002, 0.0009), (0.0005, 1e-20))
    assert scheme.profile_id == state.layout.profile_id
    assert scheme.required_fields == scheme.writes == (CLOUD, RAIN)
    assert scheme.active_processes == ("autoconversion", "accretion")
    original = state.copy()
    dt = 60
    rates = scheme.rate(state)
    changes = scheme.transfer(state, dt)
    qc, qr = state.values[CLOUD], state.values[RAIN]
    for box, (cloud, rain) in enumerate(
        zip(qc.tolist(), qr.tolist(), strict=True)
    ):
        frequency = 2.2 * rain**0.875
        production = max(0, cloud - 0.001) / 1000 + frequency * cloud
        increment = dt * production
        if rule == "wrf461":
            increment /= 1 + dt * frequency
        for fields, expected in ((rates, production), (changes, increment)):
            assert tuple(fields) == (CLOUD, RAIN)
            assert fields[RAIN][box] == pytest.approx(
                expected, rel=2e-15, abs=0
            )
            assert fields[CLOUD][box] == -fields[RAIN][box]
    assert np.all(qc + changes[CLOUD] >= 0)
    np.testing.assert_allclose(
        ((qc + changes[CLOUD]) + (qr + changes[RAIN])) * state.dry_air_mass,
        (qc + qr) * state.dry_air_mass,
        rtol=3e-16,
        atol=0,
    )
    outputs = (*rates.values(), *changes.values())
    for vector in outputs:
        assert vector.dtype == np.float64 and vector.shape == (2,)
        assert all(
            not np.shares_memory(vector, field) for field in _storage(state)
        )
    for left, right in combinations(outputs, 2):
        assert not np.shares_memory(left, right)
    changes[CLOUD].fill(0)
    _assert_unchanged(state, original)


@pytest.mark.parametrize("rule", RULES)
def test_rain_onset(rule):
    """Rain-free boxes need excess cloud, but even tiny seeds can collect."""
    scheme = KesslerStrategy(rule)
    below = np.nextafter(0.001, 0.0)
    above = np.nextafter(0.001, 1.0)
    state = _boxes((below, 0.001), (0.0, 0.0))
    for changes in (scheme.rate(state), scheme.transfer(state, 60)):
        np.testing.assert_array_equal(changes[RAIN], [0.0, 0.0])
    state.values[CLOUD][1] = above
    state.values[RAIN][0] = 1e-30
    for changes in (scheme.rate(state), scheme.transfer(state, 60)):
        assert np.all(changes[RAIN] > 0)


def test_euler_refinement():
    """Halving dt halves the global error against an independent ODE solve."""
    scheme = KesslerStrategy("forward_euler")
    total = 0.0025

    def rain_rate(_, rain):
        cloud = total - rain
        return np.maximum(0, cloud - 0.001) / 1000 + 2.2 * rain**0.875 * cloud

    solution = solve_ivp(rain_rate, (0, 60), [0.0005], rtol=1e-12, atol=1e-17)
    assert solution.success
    errors = []
    for dt in (2, 1, 0.5):
        state = _boxes()
        for _ in range(int(60 / dt)):
            for key, delta in scheme.transfer(state, dt).items():
                state.values[key][:] += delta
        errors.append(abs(state.values[RAIN][0] - solution.y[0, -1]))
        assert state.values[RAIN][1] == 0
        np.testing.assert_allclose(
            state.values[CLOUD] + state.values[RAIN],
            [total, 0.0009],
            rtol=2e-15,
            atol=0,
        )
    ratios = np.array(errors[1:]) / errors[:-1]
    assert np.all((0.49 < ratios) & (ratios < 0.51))


def test_donor_limits():
    """The explicit step can overdraw a donor the WRF map can advance."""
    state = _boxes((0.002, 0.0009), (0.0, 0.001))
    before = state.copy()
    with pytest.raises(ValueError, match="cloud water"):
        KesslerStrategy("forward_euler").transfer(state, 500)
    wrf = KesslerStrategy().transfer(state, 500)
    assert 0 < wrf[RAIN][1] < 0.0009
    _assert_unchanged(state, before)
    state.values[RAIN][1] = 0
    for rule in RULES:
        assert KesslerStrategy(rule).transfer(state, 2000)[RAIN][0] == 0.002


@pytest.mark.parametrize("rule", RULES)
def test_layout_and_mutable_state(rule):
    """Preflight all boxes, even on a zero step or when only geometry is bad."""
    scheme = KesslerStrategy(rule)
    state = _boxes()
    two_moment = BulkParticleData(
        BulkLayout.for_profile("sb2001"),
        state.volume,
        state.dry_air_mass,
        {
            **state.values,
            ("number", "cloud"): np.ones(2),
            ("number", "rain"): np.array([1.0, 0.0]),
        },
    )
    for evaluate in (scheme.rate, lambda data: scheme.transfer(data, 0)):
        with pytest.raises(TypeError, match="BulkParticleData"):
            evaluate(state.values)
        with pytest.raises(ValueError, match="kessler1969"):
            evaluate(two_moment)
        for index, value in enumerate((0, np.nan, -1, np.inf)):
            invalid = state.copy()
            _storage(invalid)[index][1] = value
            with pytest.raises(ValueError):
                evaluate(invalid)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize(
    "dt", [-1, float("inf"), float("nan"), 10**400, False, "1 s", [1]]
)
def test_interval(rule, dt):
    """Only finite nonnegative scalar seconds are valid."""
    error = TypeError if type(dt) in (bool, str, list) else ValueError
    with pytest.raises(error, match="time_step"):
        KesslerStrategy(rule).transfer(_boxes(), dt)


@pytest.mark.parametrize("rule", RULES)
def test_no_credit_for_unused_or_failed_transfer(rule):
    """A failure in the second box discards all candidate rate evidence."""
    state = _boxes((0.0009, 0.002), (0.0, 0.0))
    before = state.copy()
    with citations.collect() as run:
        scheme = BulkMicrophysicsFactory().get_strategy(
            "kessler1969", {"integration": rule}
        )
        for delta in scheme.transfer(state, 0).values():
            np.testing.assert_array_equal(delta, [0.0, 0.0])
            assert not np.shares_memory(delta, state.values[CLOUD])
        with pytest.raises(ValueError, match="cloud water"):
            scheme.transfer(state, 2001)
        huge = np.finfo(float).max
        overflow = _boxes((0.0, huge), (0.0, huge))
        with pytest.raises(FloatingPointError):
            scheme.rate(overflow)
        with pytest.raises(FloatingPointError):
            scheme.transfer(overflow, 1)
        # Conversion and accretion separately fit, but their sum overflows.
        with pytest.raises(FloatingPointError):
            scheme.rate(_boxes((0.0, 0.4545 * huge), (0.0, 1.0)))
    assert not run.cite().data()["works"]
    _assert_unchanged(state, before)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("query", ["rate", "transfer"])
def test_selected_law_only(rule, query):
    """Attribute a continuous query or Euler step only to the continuous law."""
    scheme = KesslerStrategy(rule)
    state = _boxes()

    def evaluate():
        return (
            scheme.rate(state)
            if query == "rate"
            else scheme.transfer(state, 60)
        )

    expected = evaluate()
    with citations.collect() as run:
        actual = evaluate()
    for key in expected:
        np.testing.assert_array_equal(expected[key], actual[key])
    scope = "bulk.kessler.continuous"
    if rule == "wrf461" and query == "transfer":
        scope = "bulk.kessler.wrf461"
    report = run.cite()
    assert report.snapshots()[0].data()["observed"] == [scope]
    assert len(report.data()["works"]["Kessler1969WarmRain"]["uses"]) == 1


@pytest.mark.parametrize("field", [CLOUD, RAIN])
def test_interior_rate_sensitivity(field):
    """Check slopes away from the threshold and singular rain-free limit."""
    scheme = KesslerStrategy()
    state = _boxes((0.002, 0.0009), (0.0005, 0.0001))
    qc, qr = state.values[CLOUD], state.values[RAIN]
    if field == CLOUD:
        expected = np.array([0.001, 0.0]) + 2.2 * qr**0.875
    else:
        expected = 2.2 * 0.875 * qc * qr ** (-0.125)
    plus, minus = state.copy(), state.copy()
    step = state.values[field] * 1e-5
    plus.values[field][:] += step
    minus.values[field][:] -= step
    slope = (scheme.rate(plus)[RAIN] - scheme.rate(minus)[RAIN]) / (2 * step)
    np.testing.assert_allclose(slope, expected, rtol=1e-9, atol=0)
