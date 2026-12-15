"""Analytical checks on the measures used to fit statistical particles."""

import numpy as np
from particula.particles._statistical import composition, integrals, redraw

# A few dozen fp64 roundoff units for small sums, products and logarithms.
_RTOL = 1e-14


def test_asymmetric_mass_triangle_tails():
    """Integrate both outer half-flanks of a synthetic dry mass triangle.

    Siegrist (2022), §5.24, https://stats.libretexts.org/@go/page/10364
    gives the piecewise linear PDF. The vertices 1/2, 3/4, 7/4 average
    to one in mean-mass units. The flanks have areas 1/5 and 4/5.
    Halving each base quarters its area. Each discarded or retained
    outer triangle has centroid one third of its base from the cut.
    """
    probability, mass = integrals._get_truncated_triangle_moments(
        np.array([5 / 8, 5 / 4]), mode=0.2, low=0.5, span=1.25
    )
    np.testing.assert_allclose(probability, [1 / 20, 4 / 5], rtol=_RTOL, atol=0)
    np.testing.assert_allclose(
        mass, [7 / 12 / 20, 1 - 17 / 12 / 5], rtol=_RTOL, atol=0
    )


def test_reversed_mass_cut_includes_boundary_atom():
    """Include equality when a negative coefficient selects the upper tail.

    For synthetic relative mass X = 1/2 + 3t/4 with density 2t on [0,1]
    (Siegrist 2022, §5.24, https://stats.libretexts.org/@go/page/10364),
    -2X <= -7/4 excludes t < 1/2. That quarter of the particles averages
    X = 3/4. A collapsed distribution at X = 1 contributes all its mass
    at equality. With zero coefficient the bound alone selects all or none.
    """
    probability, mass = integrals._get_linear_threshold_moments(
        coefficient=np.array([-2.0, -2.0, 0.0, 0.0]),
        bound=np.array([-1.75, -2.0, 0.0, -1.0]),
        mode=1.0,
        low=np.array([0.5, 1.0, 0.5, 0.5]),
        span=np.array([0.75, 0.0, 0.75, 0.75]),
    )
    np.testing.assert_allclose(probability, [0.75, 1, 1, 0], rtol=_RTOL, atol=0)
    np.testing.assert_allclose(mass, [13 / 16, 1, 1, 0], rtol=_RTOL, atol=0)


def test_resolved_calibration_counts_whole_dry_members():
    """Count synthetic members by dry volume and bin total dry mass by fraction.

    Particula contributors (2026), resolved calibration curve contract
    https://github.com/uncscode/particula/blob/af46a56b2c66f3e037c6fa5c4ba0f17c0430da4e/particula/particles/_statistical/integrals.py#L245-L260

    Volumes from summing dry kg divided by kg/m³ are 3.5, 1 and 1 in
    1e-21 m³. Spheres of diameter 130 and 200 nm enclose 1.15 and 4.19
    such units. In row zero the mixed member lies exactly at fractions
    (3/4, 1/4). Each qualifying fraction receives its full 4e-18 kg.
    """
    dry = np.array([[3, 1], [1, 0], [0, 2]]) * 1e-18
    water = np.array([1, 5, 6]) * 1e-18
    curves = integrals._get_resolved_row_cdfs(
        (dry, water, np.zeros(3)),
        order=np.array([2, 0, 1]),
        counts=np.array([2, 1]),
        grid=(np.array([130e-9, 200e-9]), np.array([[0.5, 0.75], [0.25, 0.5]])),
        species_density=np.array([1000.0, 2000.0]),
    )
    np.testing.assert_array_equal(curves[:, :2], [[1, 2], [1, 1]])
    # Two diameter cuts each for total kg, A and B, then fraction cuts for A, B.
    expected = np.array(
        [[2, 6, 0, 3, 2, 3, 2, 6, 4, 4], [1, 1, 1, 1, 0, 0, 0, 0, 1, 1]]
    )
    np.testing.assert_allclose(
        curves[:, 2:], expected * 1e-18, rtol=_RTOL, atol=0
    )


def test_complementary_species_mass_quantiles():
    """Interpolate synthetic composition using cumulative dry mass midpoints.

    Particula contributors (2026), quantile convention
    https://github.com/uncscode/particula/blob/af46a56b2c66f3e037c6fa5c4ba0f17c0430da4e/particula/particles/_statistical/composition.py#L153-L162

    In ascending A order the 1:3 mass split puts fractions 1/4 and 3/4
    at probabilities 1/8 and 5/8. The line between them has unit slope.
    For B the order reverses, moving the knots to 3/8 and 7/8.
    """
    quantiles = composition._get_mass_weighted_quantiles(
        np.array([[0.75, 0.25], [0.25, 0.75]]), np.array([3, 1]) * 1e-18
    )
    np.testing.assert_allclose(
        quantiles[[16, 32, 48]],
        [[3 / 8, 1 / 4], [5 / 8, 3 / 8], [3 / 4, 5 / 8]],
        rtol=_RTOL,
        atol=0,
    )


def test_dry_mass_weighted_particle_entropy():
    """Distinguish within-particle mixing from pooled composition.

    Riemer and West (2013), Table 2, H_i and H_alpha
    https://doi.org/10.5194/acp-13-11423-2013

    In the first synthetic row an equimass binary member carries 1/4 of
    the dry kg and contributes ln(2) per unit mass. In the second row the
    two species are equally abundant but every member is pure.
    """
    masses = np.array([[1, 1], [6, 0], [0, 3], [3, 0]]) * 1e-18
    entropy = redraw._get_row_mixing_entropy(masses, np.array([0, 2]))
    np.testing.assert_allclose(entropy, [np.log(2) / 4, 0], rtol=_RTOL, atol=0)
