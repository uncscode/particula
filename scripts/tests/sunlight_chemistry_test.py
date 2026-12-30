"""Offline controls for the synthetic oxygen network."""

from collections import Counter
from math import exp, pi
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from particula.dynamics.chemistry import ReactionMechanism
from scipy.integrate import solve_ivp
from studies.sunlight.high_altitude import chemistry as box
from studies.sunlight.high_altitude.rates import STRESSES, coefficients, falloff


# Independent 45-digit decimal evaluation using reciprocal falloff
# 1/(1/k_inf + 1/(k0 M)), rounded here to 15 significant digits.
@pytest.mark.parametrize(
    "temperature,pressure,expected",
    [
        (
            275.154,
            79397,
            [
                1.54387400506906e-14,
                1.28696901888936e-14,
                4.48384210230543e-15,
                1.60424369346382e-12,
                9.1159761387349e-12,
                3.93820890232624e-12,
                1.62996300503101e-17,
            ],
        ),
        (
            298,
            101325,
            [
                1.50226621610075e-14,
                1.95467790947273e-14,
                7.9601284989457e-15,
                1.66499202177544e-12,
                8.56601742591483e-12,
                3.99980258688022e-12,
                3.22581431355822e-17,
            ],
        ),
        (
            281.7,
            89879.999,
            [
                1.61344202702011e-14,
                1.46077752178388e-14,
                5.33587438184977e-15,
                1.69402253851002e-12,
                8.88824439707548e-12,
                4.08167451441424e-12,
                2.00464368272947e-17,
            ],
        ),
        (
            268.7,
            70120.001,
            [
                1.47807827546735e-14,
                1.1290183444688e-14,
                3.74587115502836e-15,
                1.51893750787931e-12,
                9.35204009881733e-12,
                3.79801967020424e-12,
                1.31611799597608e-17,
            ],
        ),
        (
            275.2,
            79500,
            [
                1.54499847204056e-14,
                1.28814226955007e-14,
                4.48945675466934e-15,
                1.60542552261414e-12,
                9.11386950021148e-12,
                3.94020721072146e-12,
                1.63239073640254e-17,
            ],
        ),
    ],
)
def test_pair_units(temperature, pressure, expected):
    """Check independent molecular anchors across the dry sweep."""
    density = pressure / (1.380649e-17 * temperature)
    assert_allclose(
        coefficients(temperature, density), expected, rtol=1e-14, atol=0
    )


def test_limits():
    """Exercise vacuum, crossover, saturation and inadmissible rates."""
    assert falloff(0, 1) == 0
    assert falloff(1, 1) == 0.3
    assert falloff(1e-90, 1) == pytest.approx(1e-90, rel=1e-4, abs=0)
    assert falloff(1e90, 1) == pytest.approx(1, rel=1e-4)
    vacuum = coefficients(298, 0)
    assert vacuum.association == vacuum.return_no == vacuum.stabilization == 0
    assert vacuum.abstraction == 5.3e-12 * exp(200 / 298)
    for args in [
        (298, 1e23, "loss2+"),
        (298, -1),
        (298, np.inf),
        (np.nan, 1),
        (300, 1),
        (298, 1, "other"),
    ]:
        with pytest.raises(ValueError):
            coefficients(*args)


@pytest.mark.parametrize("dry", box.DRY)
def test_fixed_stresses(dry):
    """Perturb the intercept and effective association before coupling."""
    t, p = box.DRY[dry]
    density = p / (1.380649e-17 * t)
    central = coefficients(t, density)
    offset = (298 - t) / (298 * t)
    high = 2.3e-11 * (298 / t) ** 0.2
    for label, sign in [("slow", -1), ("fast", 1)]:
        actual = coefficients(t, density, label)
        assert_allclose(
            actual,
            central._replace(
                titration=central.titration * (1.07 * exp(130 * offset)) ** sign
            ),
            rtol=1e-14,
        )
    for power in (1, 2):
        for sign in (-1, 1):
            actual = coefficients(
                t, density, f"loss{power}{'+' if sign > 0 else '-'}"
            )
            capture = central.association * (1.35 * exp(100 * offset)) ** (
                power * sign
            )
            intercept = (
                5.3e-12 * exp(200 / t) * (1.06 * exp(80 * offset)) ** power
            )
            assert_allclose(
                actual,
                central._replace(
                    stabilization=central.stabilization
                    / (1.1 * exp(50 * offset)) ** power,
                    association=capture,
                    abstraction=intercept * (high - capture) / high,
                ),
                rtol=1e-14,
            )
            assert_allclose(
                actual.abstraction + actual.association,
                intercept + capture * (1 - intercept / high),
                rtol=1e-14,
            )
    assert len(STRESSES) == 7


def counts(side):
    """Map repeated species to integer stoichiometry."""
    return dict(Counter("gas:" + name for name in side.split()))


@pytest.mark.parametrize(
    "mode,enabled",
    [
        ("prompt", {0, 2}),
        ("delay", {0, 1, 2}),
        ("return", {0, 1, 2, 4}),
        ("abstraction", {0, 1, 2, 5}),
        ("association", {0, 1, 2, 6}),
        ("without_association", set(range(6))),
        ("all", set(range(7))),
    ],
)
def test_native_signed_channels_and_matched_fluxes(mode, enabled):
    """Check all enabled fluxes against native orders and signed balances."""
    # Native constant placeholders check signatures and orders only.
    equations = [
        "NO2 > NO O",
        "O O2 > O3",
        "NO O3 > NO2 O2",
        "O O3 > O2 O2",
        "O NO > NO2",
        "O NO2 > NO O2",
        "O NO2 > NO3",
        "NO2 O3 > NO3 O2",
    ]
    if mode == "prompt":
        equations[0] = "NO2 O2 > NO O3"
    reactions = []
    for i, eq in enumerate(equations):
        left, right = eq.split(">")
        reactions.append(
            dict(
                id=box.CHANNELS[i],
                reactants=counts(left),
                products=counts(right),
                orders={"gas:O2": 0} if not i and mode == "prompt" else {},
                rate=dict(type="constant", k=1, units="m^3/mol/s")
                if i
                else dict(type="photolysis", units="1/s"),
            )
        )
    species = {
        "gas:" + name: dict(elements=elements)
        for name, elements in zip(
            box.SPECIES,
            [
                dict(N=1, O=1),
                dict(N=1, O=2),
                dict(O=3),
                dict(O=2),
                dict(O=1),
                dict(N=1, O=3),
            ],
            strict=True,
        )
    }
    native = ReactionMechanism(
        dict(
            version=1, basis="mol/m^3-air", species=species, reactions=reactions
        )
    )
    case = box.Case(mode, "background", 0.01, thermal=True)
    state = case.initial
    state[:6] = [3, 17, 31, -9, 1e-6, 0]
    scale = 79397 / (1.380649e-8 * 275.154)
    k = coefficients(275.154, (1e9 - 18 + 1e-6) * scale)
    values = dict(zip(species, [3, 17, 31, 209499991, 1e-6, 0], strict=True))
    expected = []
    for i, reaction in enumerate(native.reactions):
        signed = [
            dict(reaction.products).get(s, 0)
            - dict(reaction.reactants).get(s, 0)
            for s in species
        ]
        assert_array_equal(case.net[i], signed)
        rate = 0.007 if not i else k[i - 1] * scale
        expected.append(
            rate * np.prod([values[s] ** order for s, order in reaction.orders])
            if i in enabled or i == 7
            else 0
        )
    rhs = box.derivative(case, state, 0.007)
    assert_allclose(rhs[6:14], expected, rtol=1e-14)
    assert_allclose(rhs[:6], expected @ case.net, rtol=1e-14)
    off = box.Case(mode, "background", 0.01)
    expected[7] = 0
    thermal_off = box.derivative(off, state, 0.007)
    assert_allclose(thermal_off[6:14], expected, rtol=1e-14)
    assert_allclose(thermal_off[:6], expected @ off.net, rtol=1e-14)


def test_atom_pulse():
    """Resolve the first 0.001 lifetime and the decay after switch-off."""
    case = box.Case("all", "background", 0.01)
    k = coefficients(275.154, case.scale * 1e9)
    frequency = case.scale * (
        k.stabilization * box.OXYGEN
        + 40 * k.ozone_loss
        + 20 * (k.abstraction + k.association)
    )
    lifetimes = np.array([0, 0.001, 0.01, 0.1, 1, 2, 5, 10, 20])
    state = case.initial
    for light in [0.01, 0]:
        solution = solve_ivp(
            lambda _, y, light=light: box.derivative(case, y, light),
            (0, 20 / frequency),
            state,
            method="Radau",
            t_eval=lifetimes / frequency,
            atol=box.ATOL,
            rtol=2e-9,
        )
        assert solution.success
        box.audit(case, solution.y.T)
        # Freeze the sinks but retain exponential depletion of NO2.
        expected = state[4] * np.exp(-lifetimes) + 20 * light / (
            frequency - light
        ) * (np.exp(-light * solution.t) - np.exp(-lifetimes))
        assert_allclose(solution.y[4], expected, atol=1e-12, rtol=0)
        assert_allclose(solution.y[4], expected, atol=1e-17, rtol=1e-7)
        assert solution.y[4, -1] > 0
        state = solution.y[:, -1]


def test_dark_titration():
    """Compare with unequal-reactant decay and isolate thermal storage."""
    case = box.Case("all", "dark", 0)
    result = box.integrate(case, [1, 10, 100, 1000])
    k = 3e-12 * exp(-1500 / 275.154) * case.scale
    ratio = 0.125 * np.exp(-35 * k * result.seconds)
    no = 35 * ratio / (1 - ratio)
    assert_allclose(
        result.states[:, [0, 1, 2, 3, 8]],
        np.column_stack((no, 25 - no, 35 + no, 5 - no, 5 - no)),
        atol=2e-5,
        rtol=0,
    )
    assert_array_equal(result.states[:, [4, 5, 6, 7, 9, 10, 11, 12, 13, 14]], 0)
    thermal = box.integrate(box.Case("all", "dark", 0, thermal=True))
    assert thermal.stored_by_source[-1, 1] > 0
    assert_array_equal(thermal.stored_by_source[:, 0], 0)


@pytest.mark.parametrize("mixture", ["clean", "background"])
def test_strong_day(mixture):
    """Check dense states and gross integrals across refinements."""
    case = box.Case("all", mixture, 0.01)
    samples = np.unique(
        np.r_[np.arange(0, 86401, 60), 21600 + 1e-6, 64800 + 1e-6]
    )

    def sample(**options):
        result = box.integrate(case, samples, **options)
        assert result.delta_mol[-1] > 0
        assert result.pressure_pa[-1] > 79397
        assert result.stored_by_source[-1, 0] > 0
        assert_array_equal(result.stored_by_source[:, 1], 0)
        assert_allclose(result.states[-1, -1], 864 / pi, rtol=1e-12)
        return result.states[np.searchsorted(result.seconds, samples)]

    baseline = sample()
    for other in [sample(step=150), sample(step=137), sample(tighten=10)]:
        assert_allclose(other, baseline, atol=2e-5, rtol=0)
    assert np.all(baseline[-1, 6:13] > 0)


def test_rejections(monkeypatch):
    """Fail closed on invalid inputs, residuals and solver failure."""
    for args in [
        ("bad", "clean", 0.01),
        ("all", "clean", -1),
        ("all", "dark", 0.01),
        ("all", "background", np.nan),
        ("delay", "other", 0.01),
        ("all", "dark", 0, "1km", "central", True),
    ]:
        with pytest.raises(ValueError):
            box.Case(*args)
    case = box.Case("all", "dark", 0)
    for samples in [[-1], [np.nan], [86401]]:
        with pytest.raises(ValueError):
            box.integrate(case, samples)
    for index, value in [
        (0, np.nan),
        (3, 1e-7),
        (4, 1e-30),
        (8, -1e-12),
        (5, -2e-10),
    ]:
        state = case.initial
        state[index] = value
        with pytest.raises(ValueError):
            box.audit(case, state[None, :])
    state = case.initial
    state[8] = -np.finfo(float).eps
    assert box.audit(case, state[None, :])["min_extent_ppb"][2] < 0
    monkeypatch.setattr(
        box, "solve_ivp", lambda *a, **kw: SimpleNamespace(success=False)
    )
    with pytest.raises(RuntimeError):
        box.integrate(case)


def test_dense_rejection(monkeypatch):
    """Corrupt only an interpolated atom concentration, leaving nodes intact."""

    def corrupt(*args, **kwargs):
        solution = solve_ivp(*args, **kwargs)
        evaluate = solution.sol

        def dense(times):
            states = evaluate(times)
            states[4] = -1.1e-16
            return states

        solution.sol = dense
        return solution

    monkeypatch.setattr(box, "solve_ivp", corrupt)
    case = box.Case("delay", "background", 0.001)
    with pytest.raises(ValueError, match="negative concentration"):
        box.integrate(case, [22345.6789])


def test_initial_rejection(monkeypatch):
    """Even a roundoff-sized negative input is invalid at initialization."""
    monkeypatch.setitem(box.MIXTURES, "clean", (-1e-15, 20, 0))
    with pytest.raises(ValueError, match="initial inventory"):
        box.integrate(box.Case("prompt", "clean", 0.001))


def test_synthetic_contract():
    """Keep the exact reference distinct from the nominal 2 km sensitivity."""
    assert box.SCHEMA == "particula.sunlight.synthetic-oxygen/1"
    assert box.ORIGIN_UTC == "2025-07-01T06:00:00Z"
    assert box.VOLUME_M3 == 0.25
    assert box.OXYGEN == 209500000
    assert box.DRY == {
        "reference": (275.154, 79397),
        "1km": (281.7, 89879.999),
        "2km": (275.2, 79500),
        "3km": (268.7, 70120.001),
    }
    assert box.MIXTURES == {
        "clean": (0, 20, 0),
        "background": (0, 20, 40),
        "dark": (5, 20, 40),
    }
    for peak in (0.001, 0.01):
        case = box.Case("prompt", "clean", peak)
        assert not case.thermal
        assert case.light(43200) == peak
        assert all(case.light(t) == 0 for t in (0, 21600, 64800, 86400))
        assert_allclose(case.light(28800), 0.5 * peak, rtol=1e-14)


@pytest.mark.parametrize("thermal", [False, True])
def test_prompt_jacobian(thermal):
    """Compare all fifteen columns to centered differences at nonzero J."""
    case = box.Case("prompt", "background", 0.01, thermal=thermal)
    state = case.initial
    state[:3] = [3, 17, 37]
    time = 30000
    light = case.light(time)
    h = 0.125
    numerical = np.column_stack(
        [
            (
                box.derivative(case, state + delta, light)
                - box.derivative(case, state - delta, light)
            )
            / (2 * h)
            for delta in h * np.eye(15)
        ]
    )
    assert_allclose(
        box.prompt_jacobian(case, time, state), numerical, rtol=1e-9, atol=1e-15
    )


@pytest.mark.parametrize("mixture", ["clean", "background"])
@pytest.mark.parametrize("peak", [0.001, 0.01])
def test_prompt_days(mixture, peak):
    """Exercise inactive columns that broke Radau numerical differentiation."""
    for options in [{}, {"stress": "loss2+"}, {"thermal": True}]:
        case = box.Case("prompt", mixture, peak, **options)
        result = box.integrate(case, [1234.5, 43200])
        assert_array_equal(result.states[:, [4, 7, 9, 10, 11, 12]], 0)
        assert result.states[-1, 6] > 0
        assert (result.states[-1, 13] > 0) == case.thermal


@pytest.mark.parametrize("mode", sorted(set(box.MODES) - {"prompt", "all"}))
def test_partial_modes(mode):
    """Retain explicit atom dynamics under individual interventions."""
    case = box.Case(mode, "background", 0.01)
    result = box.integrate(case, [43200])
    assert result.states[result.seconds == 43200, 4].item() > 0
    assert result.states[-1, 7] > 0
    assert_array_equal(result.states[-1, 9:13] > 0, box.MODES[mode])
    assert result.states[-1, 13] == 0


def test_suffix_inventory():
    """Removing early samples must preserve pressure and molar changes."""
    case = box.Case("all", "background", 0.01)
    run = box.integrate(case)
    suffix = box.Trace(case, run.seconds[-2:], run.states[-2:], run.diagnostics)
    assert_array_equal(suffix.delta_mol, run.delta_mol[-2:])
    assert_array_equal(suffix.pressure_pa, run.pressure_pa[-2:])


def test_invalid_controls():
    """Reject unsafe tolerance overrides and undefined falloff inputs."""
    case = box.Case("all", "clean", 0.01)
    for bad in [
        1e-17,
        box.ATOL[:-1],
        box.ATOL * 2,
        np.zeros(15),
        np.full(15, np.inf),
        np.full(15, np.nan),
    ]:
        with pytest.raises(ValueError, match="absolute tolerances"):
            box.audit(case, case.initial[None, :], bad)
    for low, high in [(-1, 1), (1, 0), (0, -1), (np.nan, 1), (0, np.inf)]:
        with pytest.raises(ValueError, match="falloff"):
            falloff(low, high)


@pytest.mark.parametrize("dense_node", [True, False])
def test_predawn_production(monkeypatch, dense_node):
    """Reject small positive atom contamination up to and including dawn."""

    def corrupt(*args, **kwargs):
        solution = solve_ivp(*args, **kwargs)
        if solution.t[-1] == 21600:
            if dense_node:
                evaluate = solution.sol

                def dense(times):
                    states = evaluate(times)
                    states[4, times == 1234.5] = 1e-10
                    return states

                solution.sol = dense
            else:
                solution.y[4, -1] = 1e-10
        return solution

    monkeypatch.setattr(box, "solve_ivp", corrupt)
    case = box.Case("all", "background", 0.01)
    with pytest.raises(ValueError, match="nonzero dark production"):
        box.integrate(case, [1234.5])
