"""Independent checks for extending counter pulse rates."""

import numpy as np
import pytest
from particula.instruments.coincidence import (
    get_coincidence_corrected_rate,
    get_coincidence_recorded_rate,
)
from particula.particles.statistical_observations import get_counter_response
from particula.particles.tests.statistical_particle_data_test import (
    _fit_test_population,
    _make_singleton_fixture,
)


def test_pulse_output():
    """Use 1 L/min exactly and the nominal 3772 pulse time from TSI."""
    flow = 1000 / 60  # cm³/s
    pulse_time = 0.35e-6
    true = np.array([3622, 10000, 171429]) * flow
    recorded = get_coincidence_recorded_rate(true, pulse_time)
    # Decimal exponential at the stated concentrations. The last row
    # rounds the concentration at the peak up to an integer.
    np.testing.assert_allclose(
        recorded / true,
        [0.9790933061989244, 0.9433354498734921, 0.3678785214739890],
        rtol=1e-14,
        atol=0,
    )
    assert recorded[-1] / flow == pytest.approx(63065.04705776446, rel=1e-14)
    # Decimal bisection of the manual's implicit equation (TSI 3772/3771,
    # Table 6-1 gives the rounded 6.4% correction at 10,000 cm⁻³).
    corrected = get_coincidence_corrected_rate(10000 * flow, pulse_time)
    assert isinstance(corrected, float)
    assert corrected / flow == pytest.approx(10640.354801193214, rel=1e-14)


def test_expected_counter_response():
    """Apply coincidence only after calculating independent detector rates."""
    particles = _fit_test_population(_make_singleton_fixture())
    rates = get_counter_response(
        particles, [0, 150e-9, 1e-6], [[1, 0], [0, 0.8]], flow=[0.02, 0.1]
    )
    pulse_times = np.array([0.2, 0.5])
    raw = get_coincidence_recorded_rate(rates, pulse_times)
    expected = np.array([[0.1, 0.04], [0, 0]])
    np.testing.assert_allclose(rates, expected, rtol=1e-14, atol=0)
    np.testing.assert_allclose(
        raw, expected * np.exp(-0.02), rtol=1e-14, atol=0
    )
    np.testing.assert_allclose(
        get_coincidence_corrected_rate(raw, pulse_times),
        expected,
        rtol=1e-14,
        atol=0,
    )


def test_lower_branch_round_trip():
    """Cover the requested occupancy interval for multiple pulse times."""
    duration = np.array([1e-7, 0.35e-6, 1e-3])[:, None]
    occupancy = np.r_[np.geomspace(1e-6, 0.99, 500), np.linspace(0.9, 0.99)]
    true = occupancy / duration
    raw = get_coincidence_recorded_rate(true, duration)
    np.testing.assert_allclose(
        get_coincidence_corrected_rate(raw, duration), true, rtol=1e-9, atol=0
    )


@pytest.mark.parametrize(
    ("duration", "peak"),
    [
        (1.0, 0.36787944117144233),
        (0.35e-6, 1051084.1176326924),
        (1e-4, 3678.794411714423),
        (3.0, 0.12262648039048077),
        (1.1e-6, 334435.85561040207),
    ],
)
def test_peak(duration, peak):
    """Distinguish both neighbors of the single solution from the peak."""
    # Round exp(−1)/t from 90-digit arithmetic using the binary input t.
    assert get_coincidence_recorded_rate(1 / duration, duration) == peak
    near, exact = get_coincidence_corrected_rate(
        [np.nextafter(peak, 0), peak], duration
    )
    assert 0.9999999 < near * duration < 1
    assert exact == 1 / duration
    with pytest.raises(ValueError, match="two-solution limit"):
        get_coincidence_corrected_rate(
            [0, np.nextafter(peak, np.inf)], duration
        )


def test_peak_broadcast():
    """Refine the correct pulse times in a mix of peaks and ordinary rates."""
    times = np.array([3.0, 1.1e-6, 3.0])
    true = np.array([[1.0], [0.0]]) / times
    peaks = [0.12262648039048077, 334435.85561040207, 0.12262648039048077]
    raw = get_coincidence_recorded_rate(true, times)
    np.testing.assert_array_equal(raw, [peaks, [0, 0, 0]])
    np.testing.assert_array_equal(
        get_coincidence_corrected_rate(raw, times), true
    )


def test_two_solutions():
    """ln(2) and twice ln(2) yield the same rate for one second dead time."""
    true = np.log(2) * np.array([1, 2])
    raw = get_coincidence_recorded_rate(true, 1)
    np.testing.assert_allclose(raw, np.log(2) / 2, rtol=1e-15, atol=0)
    np.testing.assert_allclose(
        get_coincidence_corrected_rate(raw, 1), np.log(2), rtol=1e-14, atol=0
    )


def test_extreme_rates():
    """Avoid intermediate overflow or underflow for finite inputs."""
    assert get_coincidence_recorded_rate(1e308, 10) == 0
    assert get_coincidence_recorded_rate(1e300, 8e-298) == pytest.approx(
        3.667874584177687e-48, rel=1e-12, abs=0
    )
    assert get_coincidence_corrected_rate(1e-300, 1e-30) == 1e-300
    with pytest.raises(ValueError, match="floating-point range"):
        get_coincidence_corrected_rate(1.7e308, 2e-309)


@pytest.mark.parametrize(
    "model", [get_coincidence_recorded_rate, get_coincidence_corrected_rate]
)
def test_inputs(model):
    """Both models require physical inputs and broadcast without mutation."""
    assert model(0, 0.35e-6) == 0
    assert isinstance(model(0, 1), float)
    assert model(0, np.ones((2, 1))).shape == (2, 1)
    assert model([], 1).shape == (0,)
    with pytest.raises(TypeError, match="pulse_time"):
        model(0)
    with pytest.raises(ValueError, match="broadcast"):
        model([0, 0], [1, 2, 3])
    for bad in [-1, np.inf, -np.inf, np.nan, 1j]:
        with pytest.raises(ValueError, match="rate"):
            model([0, bad], 1)
        with pytest.raises(ValueError, match="pulse_time"):
            model(0, [1, bad])
    with pytest.raises(ValueError, match="pulse_time"):
        model([], 0)
