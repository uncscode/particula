"""Independent checks of warm ascent, energy export and density loading."""

import numpy as np
import pytest
from particula.dynamics import EquilibriumParcel, get_equilibrium_parcel
from scipy.integrate import quad


@pytest.mark.parametrize(
    "mode,temperature,condensed,density_temperature",
    [
        ("retain", 279.4450, 0.00356903, 279.9022),
        ("remove", 279.4198, 0.00358415, 280.8648),
    ],
)
def test_warm_limits(mode, temperature, condensed, density_temperature):
    """Resolve first saturation between two levels and check both limits."""
    levels = np.array([100000.0, 70000.0])
    path = get_equilibrium_parcel(
        levels, temperature=300, dew_point=290, liquid=mode
    )
    assert isinstance(path, EquilibriumParcel)
    assert not np.shares_memory(path.pressure, levels)
    np.testing.assert_array_equal(path.pressure, [100000, 70000])
    assert path.saturation_pressure == pytest.approx(86335.64, abs=1)
    assert path.temperature[-1] == pytest.approx(temperature, abs=0.001)
    assert path.density_temperature[-1] == pytest.approx(
        density_temperature, abs=0.001
    )
    if mode == "retain":
        assert path.liquid[-1] == pytest.approx(condensed, abs=1e-7)
        np.testing.assert_array_equal(path.exported, 0)
    else:
        assert path.exported[-1] == pytest.approx(condensed, abs=1e-7)
        np.testing.assert_array_equal(path.liquid, 0)


def _saturation(temperature):
    """Integrate Clausius–Clapeyron numerically for comparison in Pa."""
    integral, _ = quad(
        lambda t: (2501000 - 2336 * (t - 273.15)) / (461.5 * t**2),
        273.15,
        temperature,
    )
    return 611.2 * np.exp(integral)


@pytest.mark.parametrize("mode", ["retain", "remove"])
def test_energy_and_refinement(mode):
    """Close per-layer open-system enthalpy, including local liquid export."""
    onset = 86335.64190767784
    errors = []
    arrivals = []
    for n in (48, 96, 384):
        # Include the kink so each quadrature interval is smooth.
        p = np.r_[
            np.linspace(100000, onset, n + 1),
            np.linspace(onset, 70000, n + 1)[1:],
        ]
        path = get_equilibrium_parcel(
            p, temperature=300, dew_point=290, liquid=mode
        )
        t, v, liquid, out = (
            path.temperature,
            path.vapor,
            path.liquid,
            path.exported,
        )
        initial = (
            287.05 / 461.5 * _saturation(290) / (100000 - _saturation(290))
        )
        np.testing.assert_allclose(
            v + liquid + out, initial, rtol=0, atol=2e-16
        )
        np.testing.assert_allclose(v[: n + 1], initial, rtol=0, atol=2e-16)
        assert np.all(np.diff(v[n:]) < 0)
        assert np.all(np.diff(out) >= 0)
        assert np.all(np.diff(liquid) >= 0)
        np.testing.assert_allclose(
            p[n:] * v[n:] / (287.05 / 461.5 + v[n:]),
            [_saturation(temp) for temp in t[n:]],
            rtol=2e-10,
            atol=0,
        )

        # Enthalpy per kg dry air relative to dry air and liquid at 273.15 K.
        h = (1005 + 1850 * v + 4186 * liquid) * (t - 273.15) + 2501000 * v
        volume = (287.05 + 461.5 * v) * t / p
        work = (volume[:-1] + volume[1:]) / 2 * np.diff(p)
        outgoing = 4186 * ((t[:-1] + t[1:]) / 2 - 273.15) * np.diff(out)
        errors.append(np.abs(np.diff(h) - work + outgoing).sum())
        arrivals.append(t[-1])

    assert errors[1] < 0.26 * errors[0]
    assert errors[2] < 0.001  # J/kg dry air over the whole ascent
    assert abs(arrivals[1] - arrivals[2]) < 0.2 * abs(arrivals[0] - arrivals[2])


@pytest.mark.parametrize("mode", ["retain", "remove"])
def test_saturated_start_and_endpoint(mode):
    """A lift can stop at onset or start there without changing the path."""
    path = get_equilibrium_parcel(
        [100000, 70000], temperature=300, dew_point=290, liquid=mode
    )
    onset = path.saturation_pressure
    first = get_equilibrium_parcel(
        [100000, onset], temperature=300, dew_point=290, liquid=mode
    )
    assert first.saturation_pressure == onset
    np.testing.assert_array_equal(first.vapor, first.vapor[0])
    start = first.temperature[-1]
    last = get_equilibrium_parcel(
        [onset, 70000], temperature=start, dew_point=start, liquid=mode
    )
    assert last.saturation_pressure == onset
    for key in (
        "temperature",
        "vapor",
        "liquid",
        "exported",
        "density_temperature",
    ):
        assert getattr(last, key)[-1] == pytest.approx(
            getattr(path, key)[-1], rel=1e-11, abs=1e-14
        )


@pytest.mark.parametrize("dew_point", [None, 273.15, 290])
def test_unsaturated_ascent(dew_point):
    """Recover the dry or vapor-bearing adiabat when no liquid forms."""
    levels = np.array([100000, 99500, 95000])
    path = get_equilibrium_parcel(
        levels, temperature=308.15, dew_point=dew_point, liquid="remove"
    )
    assert path.saturation_pressure is None
    e = 0 if dew_point is None else _saturation(dew_point)
    water = 287.05 / 461.5 * e / (100000 - e)
    exponent = (287.05 + 461.5 * water) / (1005 + 1850 * water)
    np.testing.assert_allclose(
        path.temperature, 308.15 * (levels / 1e5) ** exponent, rtol=1e-14
    )
    np.testing.assert_allclose(path.vapor, water, rtol=1e-14)
    np.testing.assert_array_equal(path.liquid, 0)
    np.testing.assert_array_equal(path.exported, 0)
    if dew_point is None:
        np.testing.assert_array_equal(
            path.temperature, path.density_temperature
        )


@pytest.mark.parametrize(
    "pressure",
    [
        [],
        [100000],
        1e5,
        [[100000, 90000]],
        [100000, 100000],
        [90000, 100000],
        [100000, 0],
        [100000, -1],
        [100000, np.nan],
        [np.inf, 90000],
        [1e5, 1j],
        [1500, 1400],
    ],
)
def test_invalid_pressure(pressure):
    """Pressure must permit dry air and a finite strictly descending path."""
    with pytest.raises(ValueError, match="pressure"):
        get_equilibrium_parcel(
            pressure, temperature=300, dew_point=290, liquid="retain"
        )


@pytest.mark.parametrize(
    "changes",
    [
        dict(temperature=np.nan),
        dict(temperature=308.16),
        dict(temperature=273.14),
        dict(temperature=[300]),
        dict(dew_point=273.14),
        dict(dew_point=301),
        dict(dew_point=np.inf),
        dict(dew_point=[290]),
        dict(liquid="fallout"),
    ],
)
def test_invalid_launch(changes):
    """Reject supersaturation, invalid scalars and unknown liquid choices."""
    launch = dict(temperature=300, dew_point=290, liquid="remove")
    with pytest.raises(ValueError, match=next(iter(changes))):
        get_equilibrium_parcel([100000, 90000], **(launch | changes))


@pytest.mark.parametrize(
    "mode,freezing_pressure",
    [("retain", 60224.94524933587), ("remove", 60341.97316889538)],
)
@pytest.mark.parametrize("size", [2, 257])
def test_near_freezing(mode, freezing_pressure, size):
    """Resolve the warm boundary on both sparse and dense output grids."""
    # Independent integration of dp/dT to 273.15 K from saturated onset.
    # The two endpoints straddle freezing by about 7e-11 K on each side.
    warm = np.geomspace(100000, freezing_pressure + 1e-7, size)
    path = get_equilibrium_parcel(
        warm, temperature=300, dew_point=290, liquid=mode
    )
    assert 273.15 < path.temperature[-1] < 273.15 + 1e-10
    boundary = get_equilibrium_parcel(
        np.geomspace(100000, freezing_pressure, size),
        temperature=300,
        dew_point=290,
        liquid=mode,
    )
    assert 273.15 <= boundary.temperature[-1] <= 273.15 + 2e-12
    cold = np.geomspace(100000, freezing_pressure - 1e-7, size)
    with pytest.raises(ValueError, match="273.15"):
        get_equilibrium_parcel(
            cold, temperature=300, dew_point=290, liquid=mode
        )


@pytest.mark.parametrize(
    "mode,freezing_pressure",
    [("retain", 60224.94524933587), ("remove", 60341.97316889538)],
)
def test_tiny_cooling_increments_cross_freezing(mode, freezing_pressure):
    """Many cooling increments below half a temperature ulp still add up."""
    levels = np.r_[
        100000,
        np.linspace(freezing_pressure + 1e-7, freezing_pressure - 1e-7, 10001),
    ]
    with pytest.raises(ValueError, match="273.15"):
        get_equilibrium_parcel(
            levels, temperature=300, dew_point=290, liquid=mode
        )


def test_short_saturated_lift_above_freezing():
    """A dense grid must not turn a warm arrival into a cold one."""
    for size in (2, 2401):
        path = get_equilibrium_parcel(
            np.geomspace(100000, 99999.9806678203, size),
            temperature=273.15001,
            dew_point=273.15001,
            liquid="retain",
        )
        # Reversible entropy conservation gives 5e-12 K above freezing.
        assert path.temperature[-1] - 273.15 == pytest.approx(5e-12, abs=1e-13)


@pytest.mark.parametrize("dew_point", [None, 273.15, 290, 300])
def test_cold_endpoint(dew_point):
    """Reject exiting the warm range before or after saturation."""
    with pytest.raises(ValueError, match="273.15"):
        get_equilibrium_parcel(
            [100000, 40000],
            temperature=300,
            dew_point=dew_point,
            liquid="retain",
        )


@pytest.mark.parametrize("dew_point", [None, 273.15, 290, 300])
@pytest.mark.parametrize("pressure", [[100000, 611.2], [1e200, 1e-200]])
def test_pressure_floor(pressure, dew_point):
    """Even an underflowing pressure ratio reports the warm domain error."""
    with np.errstate(under="raise"), pytest.raises(ValueError, match="273.15"):
        get_equilibrium_parcel(
            pressure, temperature=300, dew_point=dew_point, liquid="retain"
        )


def test_dry_pressure_preflight_preserves_roundoff():
    """Avoid a second cutoff from rounding the inverse dry adiabat."""
    # The analytic endpoint is 273.149999999998000659 K.
    path = get_equilibrium_parcel(
        [100000, 87574.54864882572],
        temperature=283.7,
        dew_point=None,
        liquid="retain",
    )
    assert path.temperature[-1] == 273.15


def test_freezing_launch():
    """Even the shortest ascent from freezing must leave the warm range."""
    with pytest.raises(ValueError, match="273.15"):
        get_equilibrium_parcel(
            [100000, np.nextafter(100000, 0)],
            temperature=273.15,
            dew_point=273.15,
            liquid="remove",
        )
