"""Independent scale checks for homogeneous, isotropic cloud turbulence."""

import numpy as np
from numpy.testing import assert_allclose
from particula import gas

# Short products, divisions and roots of positive float64 values. Allow a
# few dozen rounding units, with no absolute floor for small SI quantities.
_RTOL = 1e-14

# Ayala et al. (2008), Part 1, Table 1, converted from cm²/s and cm²/s³.
_CLOUD_NU = 1.7e-5
_CLOUD_EPSILON = np.array([0.001, 0.01, 0.04])

# Synthetic reference eddy: speed 0.02 m/s, length 0.625 mm. Unit eddy
# Reynolds number gives ν = speed × length and ε = speed³ / length.
# Change viscosity by (6/5)^4 between rows and dissipation by 1/16
# between columns. The two independent axes separate the exponents.
_VISCOSITY = np.array([[1.25e-5], [2.592e-5]])
_DISSIPATION = np.array([0.0128, 0.0008])


def test_kinematic_viscosity_preserves_momentum_diffusion_time():
    """Equal synthetic diffusivities give equal diffusion times.

    IUPAC (2025), Gold Book K03395, https://doi.org/10.1351/goldbook.K03395.
    At fixed length L, the momentum diffusion time L²/ν scales as ρ/μ.
    Pair two fluids with equal ratios, then halve only the density.
    """
    # Dynamic viscosity (Pa s), density (kg/m³). L = 1 mm.
    states = [(1.8e-5, 1.08), (2.0e-5, 1.2), (2.0e-5, 0.6)]
    times = [1e-6 / gas.get_kinematic_viscosity(mu, rho) for mu, rho in states]
    assert_allclose(times, [0.06, 0.06, 0.03], rtol=_RTOL, atol=0)


def test_kolmogorov_time_matches_cloud_and_eddy_turnover():
    """Check turnover seconds against Ayala et al. (2008), Part 1.

    https://doi.org/10.1088/1367-2630/10/7/075015, Eq. (1) and Table 1.
    Allow one last printed digit. The synthetic eddy turns over in
    0.625 mm / (20 mm/s). Its time grows by 1.44 across viscosities
    and by four as dissipation falls.
    """
    cloud = gas.get_kolmogorov_time(_CLOUD_NU, _CLOUD_EPSILON)
    assert_allclose(cloud, [0.1304, 0.0412, 0.0206], rtol=0, atol=1e-4)
    times = gas.get_kolmogorov_time(_VISCOSITY, _DISSIPATION)
    assert_allclose(
        times, [[0.03125, 0.125], [0.045, 0.18]], rtol=_RTOL, atol=0
    )


def test_kolmogorov_length_matches_cloud_and_viscous_cutoff():
    """Check lengths in metres against Ayala et al. (2008), Part 1.

    https://doi.org/10.1088/1367-2630/10/7/075015, Eq. (1) and Table 1.
    Allow one printed digit (0.0001 cm). In the synthetic grid η scales
    by (6/5)³ down the rows and doubles at weaker dissipation.
    """
    cloud = gas.get_kolmogorov_length(_CLOUD_NU, _CLOUD_EPSILON)
    assert_allclose(cloud, [0.001488, 0.000837, 0.000592], rtol=0, atol=1e-6)
    lengths = gas.get_kolmogorov_length(_VISCOSITY, _DISSIPATION)
    assert_allclose(
        lengths, [[0.000625, 0.00125], [0.00108, 0.00216]], rtol=_RTOL, atol=0
    )


def test_kolmogorov_velocity_matches_cloud_and_eddy_speed():
    """Check speeds in m/s against Ayala et al. (2008), Part 1.

    https://doi.org/10.1088/1367-2630/10/7/075015, Eq. (1) and Table 1.
    Allow one printed digit (0.001 cm/s). The synthetic speed scales
    by 6/5 down the rows and halves at weaker dissipation.
    """
    cloud = gas.get_kolmogorov_velocity(_CLOUD_NU, _CLOUD_EPSILON)
    assert_allclose(cloud, [0.01142, 0.02031, 0.02872], rtol=0, atol=1e-5)
    speeds = gas.get_kolmogorov_velocity(_VISCOSITY, _DISSIPATION)
    assert_allclose(speeds, [[0.02, 0.01], [0.024, 0.012]], rtol=_RTOL, atol=0)


def test_fluid_rms_velocity_recovers_one_component():
    """Recover component speeds (m/s) from synthetic isotropic flows.

    Ayala et al. (2008), Part 1, §2.1 after Eq. (1),
    https://doi.org/10.1088/1367-2630/10/7/075015. Combining Rλ = u'λ/ν
    and λ = u'√(15ν/ε) gives Rλ/√15 = (u'/v_k)². Choose u' five
    and ten times the eddy speed. The second viscosity increases both
    reference speeds (0.02 and 0.01 m/s) by a factor of 6/5.
    """
    reynolds = np.sqrt(15.0) * np.array([[[25.0]], [[100.0]]])
    speeds = gas.get_fluid_rms_velocity(reynolds, _VISCOSITY, _DISSIPATION)
    assert_allclose(
        speeds,
        [[[0.1, 0.05], [0.12, 0.06]], [[0.2, 0.1], [0.24, 0.12]]],
        rtol=_RTOL,
        atol=0,
    )


def test_lagrangian_time_sets_two_thirds_energy_scale():
    """Check the energy budget implied by the model time scale.

    Ayala et al. (2008), Part 2, Table 2,
    https://doi.org/10.1088/1367-2630/10/7/075016. For synthetic isotropic
    velocities u' = 0.123 and 0.369 m/s, k = 3u'²/2 in J/kg. At constant
    ε (W/kg), ε T_L is 2k/3 in this closure.
    """
    speeds = np.array([[0.123], [0.369]])
    times = gas.get_lagrangian_integral_time(speeds, _DISSIPATION)
    energy = np.array([[0.0226935], [0.2042415]])
    assert_allclose(
        times * _DISSIPATION / energy,
        np.full((2, 2), 2 / 3),
        rtol=_RTOL,
        atol=0,
    )


def test_eulerian_length_is_half_the_integral_travel_distance():
    """Check the model length (m) at two speeds and dissipation rates.

    Ayala et al. (2008), Part 2, Table 2,
    https://doi.org/10.1088/1367-2630/10/7/075016. At 0.12 m/s with
    ε = 0.0128 m²/s³ the synthetic integral time is 1.125 s. Half
    the distance at this speed is 0.0675 m. Tripling u' multiplies
    length by 27 and dividing ε by 16 multiplies it by 16.
    """
    lengths = gas.get_eulerian_integral_length(
        np.array([[0.12], [0.36]]), _DISSIPATION
    )
    assert_allclose(
        lengths, [[0.0675, 1.08], [1.8225, 29.16]], rtol=_RTOL, atol=0
    )


def test_acceleration_variance_resolves_gap_to_asymptote():
    """Check the finite-Reynolds deficit in normalized acceleration.

    Ayala et al. (2008), Part 2, Eq. (26),
    https://doi.org/10.1088/1367-2630/10/7/075016. Subtracting the fit
    from its asymptote 7 leaves 1424/(205 + Rλ). Choose synthetic Rλ
    within the range of the low and moderate Reynolds number data
    to give denominators of 356, 534 and 1424.
    """
    variance = gas.get_normalized_accel_variance_ao2008(
        np.array([151.0, 329.0, 1219.0])
    )
    assert_allclose(7 - variance, [4, 8 / 3, 1], rtol=_RTOL, atol=0)


def test_lagrangian_taylor_time_matches_acceleration_variance():
    """Recover velocity variance from the Lagrangian curvature time.

    Ayala et al. (2008), Part 2, Eqs. (26) and (59),
    https://doi.org/10.1088/1367-2630/10/7/075016. The positive time
    satisfies τ_T² <a²> = 2u'². Synthetic eddies with speeds 0.02 and
    0.03 m/s turn over in 0.03125 and 0.02 s, giving acceleration
    scales of 0.64 and 1.5 m/s². Set u'/v_k to 5 or 10 and vary the
    dimensionless acceleration coefficient independently of Rλ.
    """
    turnover = np.array([0.03125, 0.02])[:, None, None]
    reynolds = np.sqrt(15.0) * np.array([[25.0], [100.0]])
    coefficients = np.array([3.0, 4.5])
    times = gas.get_lagrangian_taylor_microscale_time(
        turnover, reynolds, coefficients
    )
    assert np.all(times > 0)
    acceleration = np.array([0.64, 1.5])[:, None, None]
    acceleration_variance = coefficients * acceleration**2
    assert_allclose(
        times**2 * acceleration_variance,
        [[[0.02, 0.02], [0.08, 0.08]], [[0.045, 0.045], [0.18, 0.18]]],
        rtol=_RTOL,
        atol=0,
    )


def test_taylor_reynolds_number_counts_microscale_crossings():
    """Count advective crossings during one viscous diffusion time.

    Ayala et al. (2008), Part 1, §2.1 after Eq. (1),
    https://doi.org/10.1088/1367-2630/10/7/075015. In synthetic flows
    with λ = 1 cm and ν = 1.6e-5 m²/s, diffusion takes 6.25 s. Speeds
    of 0.12 and 0.34128 m/s cover 75 and 213.3 lengths. For λ = 1.5 cm
    and ν = 1.2e-5 m²/s, the number of crossings doubles.
    """
    reynolds = gas.get_taylor_microscale_reynolds_number(
        np.array([[0.12], [0.34128]]),
        np.array([0.01, 0.015]),
        np.array([1.6e-5, 1.2e-5]),
    )
    assert_allclose(reynolds, [[75, 150], [213.3, 426.6]], rtol=_RTOL, atol=0)
