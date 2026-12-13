"""Test for collision_radius_module.py module."""

import numpy as np
from particula.particles.properties.collision_radius_module import (
    get_collision_radius_mg1988,
    get_collision_radius_mzg2002,
    get_collision_radius_sr1992,
    get_collision_radius_tt2012,
    get_collision_radius_wq2022_rg,
    get_collision_radius_wq2022_rg_df,
    get_collision_radius_wq2022_rg_df_k0,
    get_collision_radius_wq2022_rg_df_k0_a13,
)


def test_mulholland_1988():
    """Test the mulholland_1988 function."""
    assert get_collision_radius_mg1988(1.5) == 1.5
    assert get_collision_radius_mg1988(0.0) == 0.0
    assert get_collision_radius_mg1988(2.5) == 2.5
    test_array = np.array([[1.5, 0.0], [1.5, 2.0]])
    np.testing.assert_array_equal(
        get_collision_radius_mg1988(test_array), test_array
    )


def test_rogak_flagan_1992():
    """Test the rogak_flagan_1992 function."""
    result = get_collision_radius_sr1992(1.5, 2.5)
    expected = np.sqrt((2.5 + 2) / 3) * 1.5
    assert np.isclose(result, expected)


def test_zurita_gotor_2002():
    """Test the zurita_gotor_2002 function."""
    result = get_collision_radius_mzg2002(1.5, 1.2)
    expected = 1.037 * (1.2**0.077) * 1.5
    assert np.isclose(result, expected)


def test_thajudeen_2012_equal_aggregate_pair_radius():
    """Recover a single effective radius from the equal-pair continuum fit.

    Thajudeen, Gopalakrishnan and Hogan (2012), Eqs. 21 and 22, first
    estimate each aggregate's Smoluchowski radius. Equation 21 raises
    the sum of those radii divided by the monomer radius to a power.
    Split the fitted pair radius equally *after* applying that power.
    Synthetic equal-size pairs use 16 and 40 monomers, 1.8 and 2.6
    fractal dimensions, and the paper's prefactor 1.3.
    https://doi.org/10.1080/02786826.2012.701353
    """
    monomer_radius = 12e-9
    dimension = np.array([1.8, 2.6])
    count = np.array([16.0, 40.0])
    gyration_radius = monomer_radius * (count / 1.3) ** (1 / dimension)

    # Values in monomer radii evaluated independently from Eqs. 21–22.
    expected = np.array([4.262239557984351, 4.696807734984364])
    actual = get_collision_radius_tt2012(
        dimension, count, gyration_radius, monomer_radius
    )
    np.testing.assert_allclose(
        actual / monomer_radius, expected, rtol=3e-14, atol=0
    )


def test_qian_2022_rg():
    """Test the qian_2022_rg function."""
    result = get_collision_radius_wq2022_rg(1.5, 0.1)
    expected = (0.973 * (1.5 / 0.1) + 0.441) * 0.1
    assert np.isclose(result, expected)


def test_qian_2022_rg_df():
    """Test the qian_2022_rg_df function."""
    result = get_collision_radius_wq2022_rg_df(2.5, 1.5, 0.1)
    expected = (0.882 * (2.5**0.223) * (1.5 / 0.1) + 0.387) * 0.1
    assert np.isclose(result, expected)


def test_qian_2022_rg_df_k0():
    """Test the qian_2022_rg_df_k0 function."""
    result = get_collision_radius_wq2022_rg_df_k0(2.5, 1.2, 1.5, 0.1)
    expected = (
        0.777 * (2.5**0.479) * (1.2**0.000970) * (1.5 / 0.1)
        + 0.267 * 1.2
        + -0.0790
    ) * 0.1
    assert np.isclose(result, expected)


def test_qian_2022_rg_df_k0_a13():
    """Test the qian_2022_rg_df_k0_a13 function."""
    result = get_collision_radius_wq2022_rg_df_k0_a13(2.5, 1.2, 0.5, 1.5, 0.1)
    expected = (
        0.876 * (2.5**0.363) * (1.2**-0.105) * (1.5 / 0.1)
        + 0.421 * 1.2
        + -0.0360 * 0.5
        + -0.227
    ) * 0.1
    assert np.isclose(result, expected)


def test_rogak_flagan_squared_effective_radius_scales_with_dimension():
    """Check the projected-area radius scaling at fixed gyration radius.

    For the simplified large-cluster area-radius expression, the
    squared collision radius in units of squared gyration radius
    rises by one third per unit of fractal dimension. The three
    synthetic dimensions lie in Rogak and Flagan's (1992) model range.
    Eggersdorfer (2012), Table 1.1, summarizes the projected-radius
    relation used here.
    https://doi.org/10.1016/0021-9797(92)90252-H
    https://doi.org/10.3929/ethz-a-007620600
    """
    radius = 135e-9
    projected = get_collision_radius_sr1992(radius, np.array([1.4, 2.0, 2.6]))
    np.testing.assert_allclose(
        np.diff((projected / radius) ** 2), 0.2, rtol=5e-14, atol=0
    )


def test_zurita_gotor_recovers_prefactor_log_slope():
    """At fixed gyration radius, the large-aggregate log slope is 0.077.

    Zurita-Gotor and Rosner (2002) give the free-molecular effective
    collision radius. Eggersdorfer (2012), Table 1.1, gives the power-law
    approximation for the single-aggregate radius. The three synthetic
    prefactors have equal spacing in log space for a secant check.
    https://doi.org/10.1006/jcis.2002.8634
    https://doi.org/10.3929/ethz-a-007620600
    """
    radius = 120e-9
    prefactor = np.array([1.0, 1.5, 2.25])
    collision = get_collision_radius_mzg2002(radius, prefactor)
    slopes = np.diff(np.log(collision / radius)) / np.diff(np.log(prefactor))
    np.testing.assert_allclose(slopes, 0.077, rtol=5e-14, atol=0)


def test_qian_gyration_fit_retains_monomer_length_contribution():
    """At fixed gyration radius, the affine fit retains a monomer term.

    Qian et al. (2022) fit free-molecular collision radii with normalized
    aggregate descriptors. Multiplying the intercept in monomer units
    by monomer radius gives equal positive radius increments for equal
    monomer-size increments. The nanometre-scale cases are synthetic.
    https://doi.org/10.1016/j.jaerosci.2021.105868
    """
    monomer = np.array([8e-9, 12e-9, 16e-9])
    collision = get_collision_radius_wq2022_rg(120e-9, monomer)
    increments = np.diff(collision)
    assert increments[0] > 0
    np.testing.assert_allclose(increments[1], increments[0], rtol=5e-14, atol=0)


def test_qian_dimension_changes_gyration_radius_slope():
    """The dimension-dependent fit separates slopes at fixed monomer size.

    Qian et al. (2022) model the free-molecular collision radius as an
    affine function of gyration radius for fixed morphology. The same
    synthetic size increment gives a larger slope for the more compact
    aggregate in the dimension-only variant.
    https://doi.org/10.1016/j.jaerosci.2021.105868
    """
    morphology = np.array([[1.7], [2.4]])
    gyration = np.array([72e-9, 96e-9, 120e-9])
    collision = get_collision_radius_wq2022_rg_df(morphology, gyration, 12e-9)
    slopes = np.diff(collision) / np.diff(gyration)
    np.testing.assert_allclose(slopes[:, 0], slopes[:, 1], rtol=5e-14, atol=0)
    assert slopes[1, 0] > slopes[0, 0]


def test_qian_prefactor_changes_monomer_contribution():
    """Isolate the prefactor-dependent intercept of the free-molecular fit.

    In the Qian et al. (2022) family, normalize lengths by monomer
    radius. At fixed gyration radius and dimension a difference between
    monomer sizes cancels the gyration contribution. Its secant slope
    increases with prefactor in this variant. Inputs are synthetic.
    https://doi.org/10.1016/j.jaerosci.2021.105868
    """
    prefactor = np.array([[1.1], [1.9]])
    monomer = np.array([8e-9, 16e-9])
    collision = get_collision_radius_wq2022_rg_df_k0(
        2.1, prefactor, 120e-9, monomer
    )
    monomer_slopes = np.diff(collision, axis=1)[:, 0] / (
        monomer[1] - monomer[0]
    )
    assert monomer_slopes[1] > monomer_slopes[0] > 0


def test_qian_anisotropy_changes_the_normalized_intercept():
    """The anisotropy contribution is linear in A13 and in monomer radius.

    Qian et al. (2022) use A13 for the largest-to-smallest inertia
    eigenvalue ratio to distinguish shapes at the same fractal dimension.
    In this free-molecular variant, equally spaced synthetic A13 values
    give equal negative changes in collision radius. Uniformly doubling
    all geometry doubles the changes in metres.
    https://doi.org/10.1016/j.jaerosci.2021.105868
    """
    anisotropy = np.array([1.5, 2.5, 3.5])
    monomer = np.array([[8e-9], [16e-9]])
    collision = get_collision_radius_wq2022_rg_df_k0_a13(
        2.1, 1.4, anisotropy, 10 * monomer, monomer
    )
    increments = np.diff(collision, axis=1)
    assert increments[0, 0] < 0
    np.testing.assert_allclose(
        increments[:, 0], increments[:, 1], rtol=1e-12, atol=0
    )
    np.testing.assert_allclose(
        increments[1], 2 * increments[0], rtol=1e-12, atol=0
    )
