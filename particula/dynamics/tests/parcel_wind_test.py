"""Independent kinematic and warm-parcel controls under transient forcing."""

from dataclasses import replace

import numpy as np
import pytest
import warp as wp
from particula.dynamics.parcel import (
    CP,
    LATENT,
    RD,
    RHO_W,
    RV,
    SIGMA,
    ParcelInitialState,
    run_parcel,
)
from particula.flow.kinematic.parcel_wind import CirrusWave, TabulatedUpdraft
from particula.util.constants import STANDARD_GRAVITY


@pytest.fixture
def initial():
    """Closed warm parcel with one soluble aerosol class."""
    return ParcelInitialState(
        np.array([70e-9]), np.array([1e7]), 0.5, 90000, 288.15, 0.0118
    )


@pytest.fixture(params=["cpu", "warp:cpu", "cuda:0"])
def device(request):
    """Exercise host and direct device backends."""
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return request.param


def test_constant_history_and_water(initial, device):
    """The same constant forcing preserves closed water and scalar results."""
    history = TabulatedUpdraft(np.array([0, 5]), np.array([1, 1]))
    options = dict(steps=40, timestep=0.125, device=device)
    with_history = run_parcel(initial, updraft=history, **options)
    baseline = run_parcel(initial, updraft=1.0, **options)
    for field in (
        "height",
        "pressure",
        "temperature",
        "wet_radius",
        "liquid",
        "vapor",
    ):
        np.testing.assert_allclose(
            getattr(with_history, field),
            getattr(baseline, field),
            rtol=1e-11,
            atol=0,
        )
    np.testing.assert_allclose(
        with_history.liquid + with_history.vapor,
        baseline.liquid[0] + baseline.vapor[0],
        rtol=0,
        atol=2e-14,
    )


def test_reversing_wave_uses_vertical_work(initial, device):
    """For dry air, temperature work and pressure follow exact displacements."""
    wave = CirrusWave(phase=np.pi / 3)
    dry = replace(
        initial, vapor=0, height=9500.0, temperature=228.0, pressure=26000.0
    )
    t = run_parcel(
        dry,
        updraft=wave,
        steps=8,
        timestep=75,
        device=device,
        phase_exchange=False,
    )
    dz = (
        0.3
        * 600
        / (2 * np.pi)
        * (np.sin(2 * np.pi * t.time / 600 + np.pi / 3) - np.sin(np.pi / 3))
    )
    temp = dry.temperature - STANDARD_GRAVITY * dz / CP
    np.testing.assert_allclose(t.height, dry.height + dz, rtol=0, atol=1e-9)
    np.testing.assert_allclose(t.temperature, temp, rtol=0, atol=2e-8)
    np.testing.assert_allclose(
        t.pressure,
        dry.pressure * (temp / dry.temperature) ** (CP / RD),
        rtol=1e-8,
    )
    assert t.height.min() < dry.height < t.height.max()


def test_short_pulse_between_output_times(initial, device):
    """A narrow triangular pulse between output times still raises the parcel."""
    wind = TabulatedUpdraft(
        np.array([0, 1.1, 1.15, 1.2, 10]), np.array([0, 0, 4, 0, 0])
    )
    t = run_parcel(
        initial,
        updraft=wind,
        steps=2,
        timestep=5,
        device=device,
        phase_exchange=False,
    )
    np.testing.assert_allclose(t.height, [0, 0.2, 0.2], atol=4e-14)
    np.testing.assert_equal(t.time, [0, 5, 10])
    assert t.temperature[-1] < initial.temperature

    # Manufacture equilibrium at a known wet radius. The large count makes
    # the liquid contribution to hydrostatic loading observable.
    dry, wet, count = 1e-6, 2e-6, 1e10
    t0, p0 = initial.temperature, initial.pressure
    activity = (wet**3 - dry**3) / (wet**3 - dry**3 + initial.kappa * dry**3)
    saturation = 611.2 * np.exp(LATENT / RV * (1 / 273.15 - 1 / t0))
    partial = (
        saturation * activity * np.exp(2 * SIGMA / (RV * RHO_W * t0 * wet))
    )
    vapor = RD / RV * partial / (p0 - partial)
    loaded = replace(
        initial,
        dry_radius=np.array([dry]),
        number=np.array([count]),
        vapor=vapor,
    )
    result = run_parcel(
        loaded,
        updraft=wind,
        steps=2,
        timestep=5,
        device=device,
        phase_exchange=False,
    )
    liquid = (
        4 * np.pi / 3 * RHO_W * (wet**3 - dry**3) * count / loaded.dry_air_mass
    )
    dz = np.array([0, 0.2, 0.2])
    temp = t0 - (1 + vapor + liquid) * STANDARD_GRAVITY * dz / CP
    pressure = p0 * (temp / t0) ** (CP / (RD + vapor * RV))
    volume = loaded.dry_air_mass * (RD + vapor * RV) * temp / pressure
    np.testing.assert_allclose(result.height, dz, rtol=0, atol=4e-14)
    np.testing.assert_allclose(result.liquid, liquid, rtol=2e-13, atol=0)
    np.testing.assert_allclose(result.vapor, vapor, rtol=2e-14, atol=0)
    np.testing.assert_allclose(result.temperature, temp, rtol=0, atol=2e-12)
    np.testing.assert_allclose(result.pressure, pressure, rtol=0, atol=2e-9)
    np.testing.assert_allclose(result.volume, volume, rtol=3e-14, atol=0)


def test_tabulated_ownership_and_support(initial):
    """Histories own their knots and reject unsupported extrapolation."""
    times = np.array([0.0, 1.0, 3.0])
    speeds = np.array([1.0, 3.0, -1.0])
    wind = TabulatedUpdraft(times, speeds)
    np.testing.assert_allclose(
        wind.displacement([0, 0.5, 1, 2, 3]), [0, 0.75, 2, 4, 4]
    )
    times[:] = 0
    speeds[:] = 0
    np.testing.assert_allclose(wind.velocity([0, 1, 2, 3]), [1, 3, 1, -1])
    with pytest.raises(ValueError):
        TabulatedUpdraft(times, speeds)
    with pytest.raises(ValueError):
        run_parcel(initial, updraft=wind, timestep=4, steps=1)
    with pytest.raises(ValueError):
        run_parcel(initial, updraft=wind, timestep=1, steps=1, gradient=True)


def test_decimal_output_endpoint(initial, device):
    """Three nominal tenths of a second end on the final tabulated knot."""
    wind = TabulatedUpdraft(np.array([0.0, 0.3]), np.array([1.0, 1.0]))
    result = run_parcel(
        initial, updraft=wind, steps=3, timestep=0.1, device=device
    )
    np.testing.assert_allclose(result.height[-1], 0.3, rtol=0, atol=1e-15)
    with pytest.raises(ValueError, match="outside"):
        wind.velocity(0.300001)
