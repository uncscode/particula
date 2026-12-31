"""Analytic controls, independent moist integration and trajectory adjoints."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
from particula.dynamics.parcel import (
    CP,
    LATENT,
    RD,
    RHO_W,
    RV,
    SIGMA,
    ParcelInitialState,
    ParcelRK23,
    ParcelROS3,
    _cpu_reference,
    _initial_radii,
    run_parcel,
)
from particula.flow.kinematic.parcel_wind import TabulatedUpdraft
from particula.util.constants import STANDARD_GRAVITY
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
from scipy.special import ndtr


@pytest.fixture
def initial():
    """One kilogram of dry air carries one three-class soluble mode."""
    return ParcelInitialState(
        dry_radius=np.array([45, 70, 110]) * 1e-9,
        number=np.array([2.5e7, 5e7, 2.5e7]),
        kappa=0.5,
        temperature=288.15,
        pressure=90000,
        vapor=0.0118,
    )


@pytest.fixture(params=["warp:cpu", "cuda:0"])
def warp_device(request):
    """Exercise Warp CPU and actual CUDA when available."""
    import warp as wp

    if request.param == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("requires an NVIDIA CUDA device")
    return request.param


def test_dry_adiabat_and_dilution(initial, warp_device):
    """Check the dry adiabat and extensive inventories in expanding air."""
    for device in ("cpu", warp_device):
        for vapor in (0.0, initial.vapor):
            case = replace(
                initial, vapor=vapor, dry_air_mass=0.35, height=500.0
            )
            result = run_parcel(
                case,
                device=device,
                updraft=1.25,
                timestep=0.1,
                steps=100,
                phase_exchange=False,
            )
            np.testing.assert_allclose(result.height, 500 + 1.25 * result.time)
            np.testing.assert_allclose(result.vapor, vapor, rtol=3e-14)
            np.testing.assert_allclose(
                result.liquid, result.liquid[0], rtol=3e-13
            )
            np.testing.assert_allclose(
                result.wet_radius / result.wet_radius[0], 1.0
            )
            assert result.volume[-1] > result.volume[0]
            first, last = (
                result.aerosol_at(i, dry_density=1770) for i in (0, -1)
            )
            for aerosol, vol in [
                (first, result.volume[0]),
                (last, result.volume[-1]),
            ]:
                np.testing.assert_array_equal(aerosol.particles.volume, [vol])
                np.testing.assert_allclose(
                    aerosol.particles.population[0], case.number
                )
                np.testing.assert_allclose(
                    aerosol.gas.concentration[0] * vol,
                    case.dry_air_mass * vapor,
                )
            np.testing.assert_allclose(
                last.particles.slot_concentration_density
                / first.particles.slot_concentration_density,
                result.volume[0] / result.volume[-1],
            )
            if vapor == 0:
                theta = result.temperature * (
                    case.pressure / result.pressure
                ) ** (RD / CP)
                np.testing.assert_allclose(theta, case.temperature, rtol=4e-12)


def test_stationary_and_evaporating_parcel(initial, warp_device):
    """Equilibrated air is stationary at rest and loses liquid on descent."""
    for device in ("cpu", warp_device):
        stationary = run_parcel(
            initial, device=device, updraft=0.0, timestep=0.1, steps=100
        )
        for name in (
            "temperature",
            "pressure",
            "vapor",
            "volume",
            "liquid",
            "wet_radius",
            "supersaturation",
        ):
            history = getattr(stationary, name)
            np.testing.assert_allclose(history / history[0], 1.0, rtol=5e-10)
        falling = run_parcel(
            initial, device=device, updraft=-1.0, timestep=0.1, steps=100
        )
        assert falling.liquid[-1] < falling.liquid[0]
        assert falling.vapor[-1] > falling.vapor[0]
        assert np.all(falling.wet_radius[-1] < falling.wet_radius[0])
        np.testing.assert_allclose(
            falling.vapor + falling.liquid,
            falling.vapor[0] + falling.liquid[0],
            atol=2e-14,
            rtol=0,
        )


def _activated_fraction(case, trajectory, sample):
    """Locate the maximum of the full κ-Köhler curve for each dry class."""
    kelvin = 2 * SIGMA / (RV * RHO_W * trajectory.temperature[sample])
    critical = []
    for dry in case.dry_radius:

        def negative_saturation(log_ratio, dry=dry):
            ratio = np.exp(log_ratio)
            return (
                -(ratio**3 - 1)
                / (ratio**3 - 1 + case.kappa)
                * np.exp(kelvin / (ratio * dry))
            )

        maximum = minimize_scalar(
            negative_saturation, bounds=(0.0, np.log(1000.0)), method="bounded"
        )
        assert maximum.success
        critical.append(dry * np.exp(maximum.x))
    return np.average(
        trajectory.wet_radius[sample] > critical, weights=case.number
    )


def test_moist_cloud_base_and_gradient(initial, warp_device):
    """At 0.05 s resolve the peak to 1% and each wet-radius history to 25 nm."""

    def solve(device, dt, speed=1.0, gradient=False):
        return run_parcel(
            initial,
            updraft=speed,
            timestep=dt,
            steps=round(100 / dt),
            device=device,
            gradient=gradient,
        )

    reference = solve("cpu", 0.05)
    fine = solve(warp_device, 0.05, gradient=True)
    coarse = solve(warp_device, 0.1, gradient=True)
    assert 0 < fine.supersaturation.argmax() < len(fine.time) - 1
    assert fine.supersaturation[0] < 0 < fine.supersaturation.max()
    assert fine.supersaturation[-1] < fine.supersaturation.max()
    assert np.all(fine.wet_radius[-1] > fine.wet_radius[0])
    # Absolute differences at every common observation, in the native units.
    limits = dict(
        height=1e-8,
        pressure=1e-3,
        temperature=2e-4,
        volume=1e-6,
        vapor=8e-8,
        liquid=8e-8,
        supersaturation=2e-5,
        wet_radius=25e-9,
    )
    for name, limit in limits.items():
        np.testing.assert_allclose(
            getattr(fine, name),
            getattr(reference, name),
            rtol=0,
            atol=limit,
            err_msg=name,
        )
    for name in ("supersaturation", "wet_radius", "liquid"):
        error = np.max(
            abs(getattr(fine, name)[::2] - getattr(reference, name)[::2])
        )
        coarse_error = np.max(
            abs(getattr(coarse, name) - getattr(reference, name)[::2])
        )
        assert error < 0.65 * coarse_error
    np.testing.assert_allclose(
        fine.supersaturation.max(), reference.supersaturation.max(), rtol=0.01
    )
    assert (
        abs(
            fine.height[fine.supersaturation.argmax()]
            - reference.height[reference.supersaturation.argmax()]
        )
        < 0.5
    )
    for t, expected in [(0, 0.0), (50, 0.75), (100, 1.0)]:
        for trajectory in (reference, fine):
            assert _activated_fraction(initial, trajectory, t * 20) == expected
    # Test the first law independently by integrating alpha dp (J/kg dry air).
    alpha = fine.volume / initial.dry_air_mass
    work = np.cumsum(0.5 * (alpha[1:] + alpha[:-1]) * np.diff(fine.pressure))
    sensible = CP * (fine.temperature[1:] - fine.temperature[0])
    latent = LATENT * (fine.liquid[1:] - fine.liquid[0])
    np.testing.assert_allclose(sensible - latent, work, atol=2e-7, rtol=0)
    np.testing.assert_allclose(
        fine.vapor + fine.liquid,
        reference.vapor[0] + reference.liquid[0],
        rtol=0,
        atol=4e-17,
    )
    for i in (0, 1000, 2000):
        snap = fine.aerosol_at(i, dry_density=1770.0)
        count = snap.particles.population[0]
        inventories = count @ snap.particles.masses[0]
        expected_dry = initial.number @ (
            (4 * np.pi / 3) * initial.dry_radius**3 * 1770.0
        )
        np.testing.assert_allclose(count, initial.number, rtol=1e-14)
        np.testing.assert_allclose(
            inventories,
            [expected_dry, fine.liquid[i] * initial.dry_air_mass],
            rtol=5e-14,
        )
    # Check the derivative of the discrete program, then its continuum limit.
    assert fine.updraft_gradient > 0
    for delta in (0.01, 0.001, 0.0001):
        fd = (
            solve(warp_device, 0.05, 1 + delta).liquid[-1]
            - solve(warp_device, 0.05, 1 - delta).liquid[-1]
        ) / (2 * delta)
        np.testing.assert_allclose(fine.updraft_gradient, fd, rtol=1e-5)
    delta = 0.001
    cpu_fd = (
        solve("cpu", 1.0, 1 + delta).liquid[-1]
        - solve("cpu", 1.0, 1 - delta).liquid[-1]
    ) / (2 * delta)
    assert abs(fine.updraft_gradient - cpu_fd) < 0.65 * abs(
        coarse.updraft_gradient - cpu_fd
    )
    np.testing.assert_allclose(fine.updraft_gradient, cpu_fd, rtol=1e-4)


@pytest.mark.parametrize(
    "changes",
    [
        {"dry_radius": np.array([0.0, 2.0])},
        {"number": np.array([-1.0, 1.0, 1.0])},
        {"vapor": -1e-4},
        {"vapor": 0.05},
        {"kappa": 0.0},
        {"dry_air_mass": 0.0},
        {"temperature": np.nan},
        {"pressure": 0.0},
        {"height": np.inf},
    ],
)
def test_reject_invalid_state(initial, changes):
    """Reject negative inventories and unsupported initial conditions."""
    with pytest.raises(ValueError):
        run_parcel(
            replace(initial, **changes), updraft=1.0, timestep=1.0, steps=1
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"steps": 0},
        {"steps": True},
        {"steps": 1.5},
        {"timestep": 0.0},
        {"updraft": np.nan},
        {"device": "other"},
        {"device": "cpu", "gradient": True},
    ],
)
def test_reject_invalid_run(initial, changes):
    """Reject invalid integration and device requests before launch."""
    options = dict(steps=1, timestep=1.0, updraft=1.0)
    with pytest.raises(ValueError):
        run_parcel(initial, **(options | changes))


def _check_relaxed_trajectory(state, **forcing):
    """Compare all samples through activation and check the water budget."""
    reference = run_parcel(state, **forcing)
    relaxed = run_parcel(state, **forcing, cpu_rtol=1e-7)
    assert reference.supersaturation.max() > 0
    for field, atol in (
        ("temperature", 1e-7),  # K
        ("supersaturation", 1e-8),
        ("liquid", 1e-10),  # kg/kg dry air
        ("vapor", 1e-10),
        ("wet_radius", 1e-12),  # m
    ):
        np.testing.assert_allclose(
            getattr(relaxed, field),
            getattr(reference, field),
            atol=atol,
            rtol=0,
        )
    np.testing.assert_allclose(
        relaxed.liquid + relaxed.vapor,
        reference.liquid[0] + state.vapor,
        atol=1e-10,
        rtol=0,
    )
    return relaxed


@pytest.mark.parametrize(
    "speed", [pytest.param(0.067, marks=pytest.mark.slow), 1.0]
)
def test_cpu_rtol_cloud_ascent(speed):
    """Sample the same kilometre of lift every ten metres at both speeds."""
    state = ParcelInitialState(
        dry_radius=np.array([60e-9, 120e-9]),
        number=np.array([5e9, 5e9]),
        kappa=0.5,
        pressure=1e5,
        temperature=288.15,
        vapor=0.0075,
    )
    _check_relaxed_trajectory(
        state, updraft=speed, timestep=10 / speed, steps=100
    )


def test_cpu_rtol_reversing_wind(initial):
    """Follow condensation and evaporation with a reversal between samples."""
    wind = TabulatedUpdraft(np.array([0, 100, 200]), np.array([2, 0, -2]))
    path = _check_relaxed_trajectory(
        initial, updraft=wind, timestep=8, steps=25
    )
    assert path.liquid.max() > 1e-4
    assert path.liquid[-1] < 1e-8


@pytest.mark.parametrize("cpu_rtol", [None, 2e-10, 1e-8])
def test_cpu_rtol_at_wind_knots(initial, cpu_rtol):
    """Apply both tolerance scales to every segment, even between samples."""
    wind = TabulatedUpdraft(np.array([0, 1, 3]), np.array([0, 1, 0]))
    with patch("particula.dynamics.parcel.solve_ivp", wraps=solve_ivp) as solve:
        result = run_parcel(
            initial, updraft=wind, timestep=3, steps=1, cpu_rtol=cpu_rtol
        )
    np.testing.assert_allclose(result.height, [0, 1.5])
    assert solve.call_count == 2
    expected = 2e-10 if cpu_rtol is None else cpu_rtol
    atol = np.array([1e-7, 1e-10, 1e-15, 1e-13, 1e-13, 1e-13])
    for call in solve.call_args_list:
        assert call.kwargs["rtol"] == expected
        np.testing.assert_array_equal(
            call.kwargs["atol"], atol * (expected / 2e-10)
        )


@pytest.mark.parametrize(
    "value",
    [True, -1, 0.0, 1e-11, 1e-6, np.inf, np.nan, "1e-8", np.array([1e-8])],
)
def test_reject_invalid_cpu_rtol(initial, value):
    """Reject nonscalars and settings outside the supported range."""
    with pytest.raises(ValueError, match="cpu_rtol"):
        run_parcel(initial, updraft=1, timestep=1, steps=1, cpu_rtol=value)


@pytest.mark.parametrize("device", ["warp:cpu", "cuda:0"])
@pytest.mark.parametrize("adaptive", [None, ParcelROS3()])
def test_reject_cpu_rtol_on_warp(initial, device, adaptive):
    """Reject even the explicit reference tolerance before a Warp launch."""
    with pytest.raises(ValueError, match="cpu_rtol"):
        run_parcel(
            initial,
            updraft=1,
            timestep=1,
            steps=1,
            device=device,
            adaptive=adaptive,
            cpu_rtol=2e-10,
        )


@pytest.mark.parametrize("cpu_rtol", [None, 1e-7])
def test_zero_heating_preserves_ascent(initial, cpu_rtol):
    """Neither zero form changes Radau steps or the trajectory."""
    args = dict(updraft=1.0, steps=8, timestep=2.5, cpu_rtol=cpu_rtol)
    reference = run_parcel(initial, **args)
    for rate in (0.0, np.zeros(8)):
        path = run_parcel(initial, heating_rate=rate, **args)
        for name in (
            "time",
            "height",
            "pressure",
            "temperature",
            "volume",
            "vapor",
            "liquid",
            "supersaturation",
            "wet_radius",
        ):
            np.testing.assert_array_equal(
                getattr(path, name), getattr(reference, name)
            )


@pytest.mark.parametrize(
    "options", [{}, {"mass_accommodation": None, "thermal_accommodation": None}]
)
def test_direct_reference_defaults(initial, options):
    """Study scripts supply wet radii and omit optional Radau controls."""
    path = _cpu_reference(
        initial, _initial_radii(initial), np.array([0.0, 10.0]), 1.0, True
    )
    expected = run_parcel(initial, updraft=1, steps=1, timestep=10, **options)
    for name, values in vars(path).items():
        if isinstance(values, np.ndarray):
            assert values.tobytes() == getattr(expected, name).tobytes()


@pytest.mark.parametrize("rate", [-20.1, 20.1])
def test_fixed_pressure_heat_capacity(initial, rate):
    """20.1 W/kg changes temperature by 0.02 K/s for any dry mass."""
    state = replace(initial, dry_air_mass=0.35)
    path = run_parcel(
        state,
        updraft=0,
        steps=4,
        timestep=2.5,
        phase_exchange=False,
        heating_rate=rate,
    )
    np.testing.assert_array_equal(path.pressure, state.pressure)
    np.testing.assert_array_equal(path.height, state.height)
    np.testing.assert_array_equal(path.vapor, state.vapor)
    np.testing.assert_allclose(
        path.temperature - state.temperature,
        np.sign(rate) * 0.02 * path.time,
        atol=1e-12,
        rtol=0,
    )


@pytest.mark.parametrize(
    "options", [{}, {"mass_accommodation": 0.1, "thermal_accommodation": 1}]
)
def test_fixed_pressure_condensation_and_evaporation(options):
    """Cool a near-saturated parcel and reheat the same droplets."""
    state = ParcelInitialState(
        dry_radius=np.array([60e-9]),
        number=np.array([4e7]),
        kappa=0.3,
        pressure=100_000,
        temperature=281.15,
        vapor=0.00662,
        dry_air_mass=0.4,
    )
    rates = np.repeat([-10.0, 10.0], 20)
    path = run_parcel(
        state,
        updraft=0,
        steps=40,
        timestep=5,
        heating_rate=rates,
        **options,
    )
    np.testing.assert_array_equal(path.pressure, state.pressure)
    assert path.liquid[20] - path.liquid[0] > 1e-4
    assert path.liquid[20] - path.liquid[-1] > 1e-4
    np.testing.assert_allclose(
        path.vapor + path.liquid,
        state.vapor + path.liquid[0],
        atol=1e-13,
        rtol=0,
    )
    # Dilute enthalpy per kg dry air referenced to the initial state.
    delta_h = 1005 * (path.temperature - state.temperature) + 2.5e6 * (
        path.vapor - state.vapor
    )
    np.testing.assert_allclose(
        delta_h[1:], 5 * np.cumsum(rates), atol=1e-8, rtol=0
    )


def test_heating_and_wind_knots(initial):
    """Wind knots between samples must not advance the heat schedule."""
    wind = TabulatedUpdraft(
        np.array([0, 1, 2, 5, 6]), np.array([0, 2, 0, -2, 0])
    )
    path = run_parcel(
        replace(initial, vapor=0),
        updraft=wind,
        timestep=2,
        steps=3,
        phase_exchange=False,
        heating_rate=np.array([-5.0, 3.0, 7.0]),
        cpu_rtol=1e-7,
    )
    np.testing.assert_allclose(
        CP * (path.temperature - initial.temperature)
        + STANDARD_GRAVITY * path.height,
        [0, -10, -4, 10],
        atol=1e-8,
        rtol=0,
    )


@pytest.mark.parametrize(
    "rate", [True, "1", 1j, np.inf, [0, np.nan], [1], [[1, 2]]]
)
def test_invalid_heating_rate(initial, rate):
    """Require one finite real rate or a vector aligned with intervals."""
    with pytest.raises(ValueError, match="heating_rate"):
        run_parcel(initial, updraft=0, steps=2, timestep=1, heating_rate=rate)


@pytest.mark.parametrize("device", ["warp:cpu", "cuda:0"])
def test_warp_rejects_heating_before_dispatch(initial, device):
    """Even a delayed heat pulse must not be silently discarded."""
    with pytest.raises(ValueError, match="heating_rate"):
        run_parcel(
            initial,
            updraft=0,
            steps=2,
            timestep=1,
            device=device,
            heating_rate=np.array([0.0, 1.0]),
        )


def test_reference_tendency_storage_and_solver_failure(initial):
    """Keep independent derivatives and report failed Radau solves."""
    with patch("particula.dynamics.parcel.solve_ivp") as solve:
        solve.return_value.success = False
        solve.return_value.message = "step rejected"
        with pytest.raises(
            ValueError, match="parcel integration failed: step rejected"
        ):
            run_parcel(initial, updraft=1, timestep=1, steps=1)
    tendency, _, state = solve.call_args.args
    first = tendency(0.0, state)
    saved = first.copy()
    warmer = state.copy()
    warmer[1] += 1.0
    second = tendency(0.0, warmer)
    assert first.shape == second.shape == state.shape
    assert not np.shares_memory(first, second)
    assert not np.shares_memory(first, state)
    np.testing.assert_array_equal(first, saved)
    assert not np.array_equal(second, saved)


def test_accommodation_at_cloud_base():
    """Lift 1000 cm⁻³ of a lognormal mode from 98% RH through cloud base."""
    pressure, temperature = 85000.0, 288.15
    vapor_pressure = (
        0.98 * 611.2 * np.exp(LATENT / RV * (1 / 273.15 - 1 / temperature))
    )
    dry_density = (pressure - vapor_pressure) / (RD * temperature)
    edges = np.geomspace(15e-9, 375e-9, 41)
    fractions = np.diff(ndtr(np.log(edges / 75e-9) / np.log(1.5)))
    state = ParcelInitialState(
        dry_radius=np.sqrt(edges[:-1] * edges[1:]),
        number=1e9 / dry_density * fractions / fractions.sum(),
        kappa=0.61,
        pressure=pressure,
        temperature=temperature,
        vapor=vapor_pressure / (RV * temperature * dry_density),
    )
    peaks = []
    for mass, thermal in [(None, None), (None, 1), (1, 1), (0.5, 1), (0.1, 1)]:
        path = run_parcel(
            state,
            updraft=0.5,
            timestep=0.2,
            steps=1000,
            mass_accommodation=mass,
            thermal_accommodation=thermal,
        )
        peak = np.argmax(path.supersaturation)
        assert 0 < peak < len(path.time) - 1
        peaks.append(path.supersaturation[peak])
        liquid = (4 * np.pi / 3 * RHO_W) * (
            (path.wet_radius**3 - state.dry_radius**3) @ state.number
        )
        np.testing.assert_allclose(
            path.vapor - state.vapor, liquid[0] - liquid, rtol=0, atol=1e-13
        )
    assert 0 < peaks[0] < peaks[1] < peaks[2] < peaks[3] < peaks[4]


@pytest.mark.parametrize(
    "name", ["mass_accommodation", "thermal_accommodation"]
)
@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        1.01,
        np.nan,
        np.inf,
        True,
        np.bool_(True),
        np.timedelta64(1, "ns"),
        "1",
        1j,
        [1],
        np.array(1),
    ],
)
def test_invalid_accommodation(initial, name, value):
    """Require a finite real scalar fraction, excluding boolean switches."""
    with pytest.raises(ValueError, match=name):
        run_parcel(initial, updraft=1, timestep=1, steps=1, **{name: value})


@pytest.mark.parametrize(
    "name", ["mass_accommodation", "thermal_accommodation"]
)
def test_unrepresentable_resistance(initial, name):
    """An overflowing resistance must not masquerade as a passive run."""
    with pytest.raises(ValueError, match="unrepresentable"):
        run_parcel(initial, updraft=1, timestep=1, steps=1, **{name: 1e-310})


@pytest.mark.parametrize(
    "name", ["mass_accommodation", "thermal_accommodation"]
)
@pytest.mark.parametrize(
    "options",
    [
        {"device": "warp:cpu"},
        {"device": "cuda:0"},
        {"adaptive": ParcelRK23()},
        {"adaptive": ParcelROS3()},
        {"gradient": True},
        {"device": "warp:cpu", "gradient": True},
        {"device": "cuda", "adaptive": ParcelROS3()},
    ],
)
def test_accommodation_requires_forward_cpu(initial, name, options):
    """Reject unsupported controls before dispatch or device initialization."""
    with pytest.raises(ValueError, match="accommodation requires single-water"):
        run_parcel(
            initial, updraft=1, timestep=1, steps=1, **options, **{name: 1}
        )


def test_passive_accommodation_ignores_unused_resistance(initial):
    """Cooling without phase exchange needs no finite growth resistance."""
    forcing = dict(
        updraft=0, heating_rate=-5, timestep=0.5, steps=4, phase_exchange=False
    )
    expected = run_parcel(initial, **forcing)
    passive = run_parcel(
        initial,
        **forcing,
        mass_accommodation=1e-310,
        thermal_accommodation=1e-310,
    )
    for name in ("temperature", "vapor", "liquid", "wet_radius"):
        np.testing.assert_array_equal(
            getattr(passive, name), getattr(expected, name)
        )
