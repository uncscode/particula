"""Point coefficients and hydrostatic integrals for dry molecular air."""

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from numpy.testing import assert_allclose, assert_array_equal
from particula.optics import (
    get_molecular_backscatter_coefficient,
    get_molecular_scattering_coefficient,
    molecular_column,
)

WAVE = np.array([355e-9, 386.7e-9, 532e-9])


def test_molecular_point_and_dipole_normalization():
    """Anchor the point coefficient to the published 550 nm depth."""
    scattering = get_molecular_scattering_coefficient(550e-9, 101325, 288.15)
    backscatter = get_molecular_backscatter_coefficient(550e-9, 101325, 288.15)
    assert np.isscalar(scattering)
    assert np.isscalar(backscatter)
    # Hansen & Travis (1974), p. 544, rounded optical depth at 0.55 µm.
    assert_allclose(scattering * 8434.66, 0.0973, rtol=5e-4)
    # Normalize the unpolarized dipole pattern over azimuth and cos(theta).
    mu, weights = leggauss(2)
    integral = 2 * np.pi * np.dot(weights, 1 + mu**2)
    assert_allclose(backscatter, scattering * 2 / integral, rtol=2e-15)


def test_nonisothermal_hydrostatic_integral():
    """Integrate a profile with a linear lapse rate in geometric height."""
    # Independent dry-air gas constant [J kg⁻¹ K⁻¹] and gravity [m s⁻²].
    gas_constant = 8.31446261815324 / 0.0289644
    gravity = 9.80665
    lapse = 0.0065

    def pressure(height):
        return 101325 * (1 - lapse * height / 288.15) ** (
            gravity / (gas_constant * lapse)
        )

    height = np.array([8000.0, 1000.0, 0.0])
    gas = np.array([[0.02, 0.01, 0.03], [0.002, 0.0, 0.001]])
    column = molecular_column(WAVE, height, pressure(height), gas)
    nodes, weights = leggauss(12)
    half_depth = -np.diff(height) / 2
    z = height[1:, None] + half_depth[:, None] * (1 + nodes)
    scattering = get_molecular_scattering_coefficient(
        WAVE, pressure(z)[..., None], (288.15 - lapse * z)[..., None]
    )
    integrated = half_depth[:, None] * (weights @ scattering)
    assert_allclose(column.optical_depth, integrated + gas, rtol=2e-14)
    assert_allclose(
        column.single_scattering_albedo,
        integrated / (integrated + gas),
        rtol=2e-14,
    )


def test_three_wavelength_layer_means():
    """Reproduce the 100 m example in km⁻¹ and km⁻¹ sr⁻¹."""
    height = np.array([100.0, 0.0])
    pressure = 101325 * np.exp(-height / 8434.5)
    column = molecular_column(WAVE, height, pressure, np.zeros((1, 3)))
    mean = column.optical_depth[0] / 0.1
    assert_allclose(
        mean, [0.06981173, 0.04884055, 0.01313203], rtol=0, atol=5e-9
    )
    # Match the example's rounded scale height exactly. The logarithmic
    # pressure mean gives the mean density of an isothermal layer.
    temperature = 8434.5 * 9.80665 * 0.0289644 / 8.31446261815324
    mean_pressure = (pressure[1] - pressure[0]) / np.log(
        pressure[1] / pressure[0]
    )
    assert_allclose(
        1000
        * get_molecular_scattering_coefficient(
            WAVE, mean_pressure, temperature
        ),
        mean,
        rtol=2e-14,
    )
    assert_allclose(
        1000
        * get_molecular_backscatter_coefficient(
            WAVE, mean_pressure, temperature
        ),
        [0.00833316, 0.00582991, 0.00156752],
        rtol=0,
        atol=5e-9,
    )
    surface = get_molecular_scattering_coefficient(WAVE, 101325, 288.15)
    assert_allclose(
        1000 * surface, [0.07022506, 0.04912972, 0.01320978], rtol=0, atol=5e-9
    )


@pytest.mark.parametrize(
    "coefficient",
    [
        get_molecular_scattering_coefficient,
        get_molecular_backscatter_coefficient,
    ],
)
def test_molecular_broadcast_and_vacuum(coefficient):
    """Broadcast profiles over wavelengths and preserve exact zero pressure."""
    pressure = np.array([[0], [50000], [100000]])
    reference = coefficient(WAVE, 100000, 300)
    result = coefficient(WAVE, pressure, [[300], [250], [300]])
    assert_array_equal(result[0], np.zeros(3))
    assert_allclose(result[1:], [[0.6], [1.0]] * reference, rtol=2e-15)
    assert_allclose(
        coefficient(WAVE, pressure[:, 0], 300),
        reference * [0, 0.5, 1],
        rtol=2e-15,
    )


@pytest.mark.parametrize("index", range(3))
@pytest.mark.parametrize("bad", [-1, np.inf, np.nan, 1j, [], [1, 2]])
def test_invalid_point_inputs(index, bad):
    """Reject invalid fields and incompatible shapes, even in vacuum."""
    args = [WAVE, np.zeros(3), np.full(3, 288.15)]
    args[index] = bad
    with pytest.raises(ValueError):
        get_molecular_backscatter_coefficient(*args)


@pytest.mark.parametrize("wave, temperature", [(0, 288.15), (532e-9, 0)])
def test_invalid_zero_inputs(wave, temperature):
    """Only pressure can be zero."""
    with pytest.raises(ValueError):
        get_molecular_scattering_coefficient(wave, 0, temperature)


def test_molecular_overflow():
    """Reject a wavelength that would produce infinite scattering."""
    with pytest.raises(ValueError, match="numerical range"):
        get_molecular_scattering_coefficient(1e-60, 101325, 288.15)
