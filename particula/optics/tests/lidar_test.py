"""Independent single-scattering and range geometry checks."""

from math import exp

import numpy as np
import pytest
from particula.optics import (
    get_column_optics,
    get_lidar_gate_integral,
    get_molecular_backscatter_coefficient,
    get_molecular_scattering_coefficient,
)
from scipy.integrate import quad


@pytest.mark.parametrize(
    ("order", "expected"),
    [
        ([0, 1], [0.00323977224, 0.000569568115]),
        ([1, 0], [0.000768836536, 0.00299068671]),
    ],
)
def test_view_from_either_end(order, expected):
    """Direct transmission is invariant but the layer returns change."""
    alpha = np.array([0.00015, 0.00004])[order]
    ratio = np.array([40, 50])[order]
    gates = [[0, 1000], [1000, 2000]]
    direct = get_column_optics(alpha, 1000).transmission
    np.testing.assert_allclose(direct, 0.82695913, rtol=5e-9)
    actual = get_lidar_gate_integral(
        alpha, alpha / ratio, [0, 1000, 2000], gates
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-9)
    depth = alpha * 1000
    analytic = (
        np.exp(-2 * np.array([0, depth[0]]))
        * (1 - np.exp(-2 * depth))
        / (2 * ratio)
    )
    np.testing.assert_allclose(actual, analytic, rtol=2e-15)


def test_crossing_gates_and_additivity():
    """Check gaps, overlap, arbitrary order and a split inside a layer."""
    gates = np.array([[5, 9], [1, 9], [1, 5], [6, 6.5], [1, 9]])
    actual = get_lidar_gate_integral(
        [0.3, 0.1, 0.4], [0.01, 0.03, 0.02], [0, 2, 7, 10], gates
    )

    def integrand(r):
        depth = 0.3 * min(r, 2) + 0.1 * np.clip(r - 2, 0, 5)
        depth += 0.4 * max(r - 7, 0)
        beta = 0.01 if r < 2 else 0.03 if r < 7 else 0.02
        return beta * exp(-2 * depth)

    expected = [quad(integrand, a, b, points=[2, 7])[0] for a, b in gates]
    np.testing.assert_allclose(actual, expected, rtol=2e-15)
    np.testing.assert_allclose(actual[0] + actual[2], actual[1], rtol=2e-15)


@pytest.mark.parametrize("alpha", [0.0, 1e-20, 1e-10])
def test_thin_gate_behind_opaque_layer(alpha):
    """Keep a weak signal even below roundoff relative to the first gate."""
    result = get_lidar_gate_integral([25, alpha], [1, 0.5], [0, 1, 4], [[2, 4]])
    # First order in alpha across the last two metres of the second layer.
    np.testing.assert_allclose(
        result, [exp(-50) * (1 - 4 * alpha)], rtol=2e-15, atol=0
    )


@pytest.mark.parametrize("layers", [1, 100, 1000])
def test_faint_integral_survives_underflow_per_metre(layers):
    """Refining a 100 km Rayleigh gate behind depth 370 preserves its sum."""
    result = get_lidar_gate_integral(
        np.r_[0.037, np.full(layers, 1e-5)],
        np.r_[0, np.full(layers, 3e-5 / (8 * np.pi))],
        np.r_[0, np.linspace(10000, 110000, layers + 1)],
        [[10000, 110000], [0, 110000]],
    )
    # Including the non-scattering foreground must give the same integral.
    # exp(-740) * (1 - exp(-2)) * 3 / (16π), rounded to float64.
    np.testing.assert_array_equal(result, [2.1616e-323] * 2)


@pytest.mark.parametrize("scale", [2.0**-1000, 1.0, 2.0**1000])
def test_length_scale_cancels_before_attenuation(scale):
    """Keep depth and lidar ratio fixed over a wide floating-point range."""
    result = get_lidar_gate_integral(
        [100 / scale, 0.125 / scale],
        [0, 0.015625 / scale],
        [0, scale, 2 * scale],
        [[scale, 2 * scale]],
    )
    expected = exp(-200) * (1 - exp(-0.25)) / 16
    np.testing.assert_allclose(result, [expected], rtol=2e-15, atol=0)


def test_attenuated_integral_fits_despite_large_unattenuated_return():
    """Avoid overflowing the backscatter times path before attenuation."""
    result = get_lidar_gate_integral([0.23], [1e308], [0, 20], [[10, 20]])
    expected = 1e308 * exp(-4.6) * (1 - exp(-4.6)) / 0.46
    np.testing.assert_allclose(result, [expected], rtol=2e-15, atol=0)


def test_integral_survives_underflow_of_one_way_transmission():
    """A very large source can offset even an unrepresentable exp(-750)."""
    result = get_lidar_gate_integral(
        [750, 0], [0, 1e308], [0, 1, 1e24], [[1, 1e24]]
    )
    # 1e308 × (1e24 - 1) × exp(-1500), rounded to float64.
    np.testing.assert_array_equal(result, [3.6166e-320])


def test_material_beyond_last_gate_does_not_overflow():
    """Do not accumulate unneeded optical depths beyond the gate."""
    result = get_lidar_gate_integral([1, 1e308], [1, 1], [0, 1, 3], [[0, 1]])
    np.testing.assert_allclose(result, [(1 - exp(-2)) / 2], rtol=2e-15)


def test_molecular_profile():
    """The point coefficients are already differential at 180 degrees."""
    pressure = np.array([101325, 85000])
    alpha = get_molecular_scattering_coefficient(532e-9, pressure, 288)
    beta = get_molecular_backscatter_coefficient(532e-9, pressure, 288)
    result = get_lidar_gate_integral(alpha, beta, [0, 500, 2000], [[0, 2000]])
    transmission = get_column_optics(alpha, [500, 1500]).transmission
    expected = 3 / (16 * np.pi) * (1 - transmission**2)
    np.testing.assert_allclose(result, [expected], rtol=5e-15)


def test_pi_chamber_gate_means():
    """Reproduce joint.gate_signal on the 48-cell, top-down 1 m geometry."""
    # Frozen from studies/pi-chamber-flow/joint.py with the synthetic
    # bottom-up fields below. Keep the library suite independent of pandas.
    cell = np.arange(48)
    alpha = (cell + 1) / 50
    beta = (48 - cell) / 4000
    height = np.array([0, 0.015, 0.045, 0.09, 0.27, 0.45, 0.60, 0.75, 0.99])
    expected = [
        0.0045044088137557925,
        0.004496018304761545,
        0.004354837300614407,
        0.0041737850210774915,
        0.003597488644762886,
        0.0031051119356792526,
        0.002653506778884601,
        0.0020427771728235684,
        0.00024525426228041693,
    ]
    near = 1 - np.minimum(1, height + 0.0075)
    far = 1 - np.maximum(0, height - 0.0075)
    integral = get_lidar_gate_integral(
        alpha[::-1],
        beta[::-1],
        np.linspace(0, 1, 49),
        np.column_stack((near, far)),
    )
    np.testing.assert_allclose(integral / (far - near), expected, rtol=5e-14)


def test_zero_return_and_empty_gates():
    """Zero backscatter and complete attenuation both give zero."""
    args = ([1000, 1], [0, 1], [0, 1, 2])
    result = get_lidar_gate_integral(*args, [[0, 1], [1, 2]])
    np.testing.assert_array_equal(result, [0, 0])
    assert get_lidar_gate_integral(*args, np.empty((0, 2))).shape == (0,)


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        (0, []),
        (0, [[1, 2]]),
        (0, [-1, 0]),
        (0, [1, np.nan]),
        (0, np.ma.array([1, 2], mask=[True, False])),
        (1, [0]),
        (1, [1, -1]),
        (1, [1, 1j]),
        (1, [1, np.inf]),
        (2, [0, 1]),
        (2, [1, 2, 3]),
        (2, [0, 2, 2]),
        (2, [0, 2, 1]),
        (2, [0, np.nan, 2]),
        (3, [0, 1]),
        (3, [[0, 1, 2]]),
        (3, [[0, np.inf]]),
        (3, [[0, np.ma.masked]]),
        (3, [[-1, 1]]),
        (3, [[0, 3]]),
        (3, [[1, 1]]),
        (3, [[2, 1]]),
        (0, [1e308, 1e308]),
        (1, [1e308, 1e308]),
    ],
)
def test_invalid_profile_or_gates(field, invalid):
    """Reject invalid inputs and numerical overflow without clipping."""
    args = [[0, 0], [1, 1], [0, 1, 2], [[0, 2]]]
    args[field] = invalid
    with pytest.raises(ValueError):
        get_lidar_gate_integral(*args)
