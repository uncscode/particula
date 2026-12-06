"""Checks for the published Ayala covariance and its units."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from particula.dynamics.coagulation.turbulent_dns_kernel import (
    turbulent_dns_kernel_ao2008,
)
from particula.dynamics.coagulation.turbulent_dns_kernel.phi_ao2008 import (
    get_phi_ao2008,
)
from particula.dynamics.coagulation.turbulent_dns_kernel.sigma_relative_velocity_ao2008 import (
    get_relative_velocity_variance,
)
from scipy.constants import g
from scipy.integrate import quad


def test_ayala_pair_history_matches_velocity_correlation_integral():
    """Check the corrigendum's grouping against the integral in Eq. (72)."""
    time_scale, length_scale = 0.38, 0.024
    response = np.array([0.0138, 0.0118])
    velocity = g * response

    def integrand(ratio):
        # Write t2 = ratio*t1, then integrate t1 analytically.
        spatial_rate = abs(velocity[0] - ratio * velocity[1]) / length_scale
        rate = (
            1 / response[0]
            + ratio / response[1]
            + abs(1 - ratio) / time_scale
            + spatial_rate
        )
        return (1 - spatial_rate / rate) / rate**2

    crossing = velocity[0] / velocity[1]
    expected = sum(
        quad(integrand, lo, hi, epsabs=1e-14, epsrel=1e-11)[0]
        for lo, hi in ((0, 1), (1, crossing), (crossing, np.inf))
    )
    actual = get_phi_ao2008(time_scale, length_scale, response, velocity)
    assert_allclose(actual[0, 1], expected, rtol=1e-10, atol=0)


def test_ayala_relative_variance_for_unequal_spatial_and_temporal_ratios():
    """Use the 30 and 32.5 µm Stokes pair in the flow of Figure 18(a)."""
    radii = np.array([30e-6, 32.5e-6])
    viscosity, dissipation, reynolds = 1.7e-5, 0.04, 72.41
    u_rms = np.sqrt(reynolds) * (viscosity * dissipation / 15) ** 0.25
    a0 = (11 + 7 * reynolds) / (205 + reynolds)
    response = (2000 / (9 * viscosity)) * radii**2
    variance = get_relative_velocity_variance(
        fluid_rms_velocity=u_rms,
        collisional_radius=radii[:, None] + radii[None, :],
        particle_inertia_time=response,
        particle_velocity=g * response,
        taylor_microscale=reynolds * viscosity / u_rms,
        eulerian_integral_length=u_rms**3 / (2 * dissipation),
        lagrangian_integral_time=u_rms**2 / dissipation,
        lagrangian_taylor_microscale_time=np.sqrt(
            2 * reynolds * viscosity / (np.sqrt(15) * a0 * dissipation)
        ),
    )
    # Quadrature of Eqs. (72) and (73), using the spatial beta for e1 and e2.
    assert_allclose(variance[0, 1], 4.6200528e-5, rtol=2e-8, atol=0)


@pytest.mark.parametrize("beta", [1.84, np.sqrt(0.5)])
def test_ayala_variance_in_damped_oscillatory_and_repeated_root_regimes(beta):
    """Integrate the real correlation directly for identical droplets."""
    u_rms, length, integral_time = 0.12, 0.03, 0.38
    response, velocity, contact = 0.012, 0.11, 0.003
    z = 0.24
    temporal_root = np.sqrt(1 - 2 * z**2)
    slow, fast = 1 + temporal_root, 1 - temporal_root
    inverse_length = 1 / (beta**2 * length)
    frequency = np.sqrt(max(0, 2 * beta**2 - 1))

    def spatial(lag):
        w = lag * inverse_length
        decay = np.exp(-w)
        wave = w * np.sinc(frequency * w / np.pi)
        longitudinal = decay * (np.cos(frequency * w) + wave)
        derivative = -decay * (1 + frequency**2) * wave * inverse_length
        return longitudinal, longitudinal + lag * derivative / 2

    def integrand(time):
        temporal = (
            slow * np.exp(-2 * time / (integral_time * slow))
            - fast * np.exp(-2 * time / (integral_time * fast))
        ) / (2 * temporal_root)
        return temporal * spatial(velocity * time)[1] * np.exp(-time / response)

    single_variance = (
        u_rms**2 * quad(integrand, 0, np.inf, epsabs=1e-13)[0] / response
    )
    # For identical droplets, the zero-separation covariance is the single
    # variance, and the contact covariance is attenuated by f₂(R).
    expected = 2 * single_variance * (1 - spatial(contact)[0])
    actual = get_relative_velocity_variance(
        u_rms,
        np.array([[contact]]),
        np.array([response]),
        np.array([velocity]),
        beta * length / np.sqrt(2),
        length,
        integral_time,
        z * integral_time,
    )
    assert_allclose(actual, [[expected]], rtol=2e-7, atol=0)


@pytest.mark.parametrize("variance", [4e-4, -4e-4])
def test_system_state_treats_radial_dispersion_as_a_speed(
    monkeypatch, variance
):
    """Convert a positive variance to m/s and reject a negative variance."""

    def supplied_variance(**kwargs):
        return np.array([[variance]])

    def read_dispersion(**kwargs):
        return kwargs["velocity_dispersion"]

    monkeypatch.setattr(
        turbulent_dns_kernel_ao2008,
        "get_relative_velocity_variance",
        supplied_variance,
    )
    monkeypatch.setattr(
        turbulent_dns_kernel_ao2008,
        "get_turbulent_dns_kernel_ao2008",
        read_dispersion,
    )
    calculate = turbulent_dns_kernel_ao2008.get_turbulent_dns_kernel_ao2008_via_system_state
    args = (np.array([30e-6]), 1000.0, 1.0, 273.0, 72.41, 0.0, 0.04)
    if variance < 0:
        with pytest.raises(ValueError, match="variance must be nonnegative"):
            calculate(*args)
    else:
        assert_allclose(calculate(*args), [[0.02]], rtol=1e-14, atol=0)
