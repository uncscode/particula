"""Warp scientific checks for dispersion and weak-interaction capture."""

# ruff: noqa: E402
# mypy: disable-error-code="valid-type,index"

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from particula.gpu.dynamics.van_der_waals import (
    CaptureData,
    _expm1,
    _hamaker,
    capture_pair_wp,
    prepare_capture,
)

pytestmark = pytest.mark.warp


@pytest.fixture(params=["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def device(request):
    """Exercise each Warp check on the available native devices."""
    if request.param == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return request.param


@wp.kernel(module="unique")
def _values_expm1(values: wp.array(dtype=wp.float64)):
    i = wp.tid()
    values[i] = _expm1(values[i])


@wp.kernel(module="unique")
def _values_hamaker(
    distance_ratio: wp.array(dtype=wp.float64),
    radius_fraction: wp.array(dtype=wp.float64),
    values: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    values[i] = _hamaker(distance_ratio[i], radius_fraction[i])


@wp.kernel(module="unique")
def _capture(
    material: CaptureData,
    inputs: wp.array(dtype=wp.float64),
    output: wp.array(dtype=wp.float64),
):
    output[0] = capture_pair_wp(
        material,
        inputs[0],
        inputs[1],
        inputs[2],
        inputs[3],
        wp.float64(0),
        wp.float64(0),
        inputs[4],
        inputs[5],
    )


def test_weak_boltzmann_weight_preserves_small_signed_perturbations(device):
    """Test the first two Taylor terms of the normalized Boltzmann weight.

    The Coulomb resistance uses exp(x)-1 for dimensionless contact
    energy x. At synthetic x = +/- 1e-10, the cubic term is smaller
    than float64 resolution and the result keeps its sign.
    """
    energy = np.array([-1e-10, 1e-10])
    expected = energy + 0.5 * energy**2
    values = wp.array(energy, dtype=wp.float64, device=device)
    wp.launch(_values_expm1, 2, inputs=[values], device=device)
    np.testing.assert_allclose(values.numpy(), expected, rtol=2e-15, atol=0)


def test_device_hamaker_matches_published_unequal_sphere_table(device):
    """Recover two tabulated unequal-sphere interaction energies.

    Hamaker (1937), Table I, reports -U/A for diameter ratios 2 and 5
    at gaps of 0.02 and 0.20 small-sphere diameters. Convert to the
    device's contact-to-centre-distance and radius-fraction inputs.
    The relative tolerance allows the table's three-digit rounding.
    https://doi.org/10.1016/S0031-8914(37)80203-7
    """
    ratio = np.array([2.0, 5.0])
    gap_diameter = np.array([0.02, 0.20])
    distance = wp.array(
        (1 + ratio) / (1 + ratio + 2 * gap_diameter),
        dtype=wp.float64,
        device=device,
    )
    fraction = wp.array(1 / (1 + ratio), dtype=wp.float64, device=device)
    values = wp.zeros(2, dtype=wp.float64, device=device)
    wp.launch(
        _values_hamaker, 2, inputs=[distance, fraction, values], device=device
    )
    np.testing.assert_allclose(
        values.numpy(), [-2.25, -0.134], rtol=0.004, atol=0
    )


def test_device_capture_reaches_ballistic_limit_at_tiny_positive_dispersion(
    device,
):
    """At vanishing attraction the ballistic hard-sphere rate stays finite.

    Ouyang, Gopalakrishnan and Hogan (2012) treat dispersion enhancement
    above the hard-sphere collision rate. For synthetic unequal neutral
    spheres, a large relative diffusivity puts the pair in the ballistic
    asymptote. A tiny positive Hamaker constant brings the end-of-grid
    gap below the resolution of 1.0 in float64.
    https://doi.org/10.1063/1.4742064
    """
    radius_i, radius_j = 20e-9, 45e-9
    mass_i, mass_j = 1e-19, 4e-19
    temperature = 300.0
    values = wp.array(
        [radius_i, radius_j, mass_i, mass_j, 0.1, temperature],
        dtype=wp.float64,
        device=device,
    )
    material = prepare_capture(1e-64, 1, device)
    output = wp.zeros(1, dtype=wp.float64, device=device)
    wp.launch(_capture, 1, inputs=[material, values, output], device=device)
    mean_speed = np.sqrt(
        8 * 1.380649e-23 * temperature / np.pi * (1 / mass_i + 1 / mass_j)
    )
    expected = np.pi * (radius_i + radius_j) ** 2 * mean_speed
    assert output.numpy()[0] == pytest.approx(expected, rel=2e-6, abs=0)
