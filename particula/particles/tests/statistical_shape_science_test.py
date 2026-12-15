"""Conservation and analytical integrals for evolved statistical particles."""

import numpy as np
from particula.particles._statistical import condensation_shape as shape
from particula.particles._statistical import packet_ops

# Allow fp64 accumulation, including the 24-point diameter quadrature.
_RTOL = 3e-14


def test_number_density_from_endpoint_moments():
    """Recover oppositely tilted linear PDFs from synthetic endpoint counts.

    Particula contributors (2026), linear number density convention
    https://github.com/uncscode/particula/blob/af46a56b2c66f3e037c6fa5c4ba0f17c0430da4e/particula/particles/_statistical/condensation_shape.py#L22-L30

    The second endpoint represents the mean coordinate E[t]. Integrating
    t(1/2 + t) over [0,1] gives 7/12. Reflecting that normalized density
    gives 5/12. Multiplying all counts on a flank leaves its PDF unchanged.
    """
    intercept, slope = shape._get_number_density(
        np.array([[5.0, 7.0], [14.0, 10.0], [3.0, 3.0]])
    )
    np.testing.assert_allclose(intercept, [0.5, 1.5, 1], rtol=_RTOL, atol=0)
    np.testing.assert_allclose(slope, [1, -1, 0], rtol=_RTOL, atol=0)


def test_probability_coordinates_in_sparse_tail():
    """Resolve tiny synthetic probabilities on rising and falling flanks.

    Siegrist (2022), §5.24, https://stats.libretexts.org/@go/page/10364
    gives the endpoint-mode triangle CDFs t² and 1 - (1 - t)². The
    falling flank therefore has t = p/2 + O(p²) near zero. At p = 1e-20
    that correction is below fp64 precision. Uniform density gives t = p.
    """
    coordinates = shape._get_probability_coordinates(
        np.array([0.0, 1e-20, 0.75, 1.0]),
        np.array([[0.0], [2.0], [1.0]]),
        np.array([[2.0], [-2.0], [0.0]]),
    )
    np.testing.assert_allclose(
        coordinates,
        [[0, 1e-10, np.sqrt(0.75), 1], [0, 5e-21, 0.5, 1], [0, 1e-20, 0.75, 1]],
        rtol=_RTOL,
        atol=0,
    )


def test_cut_moments_on_descending_flank():
    """Integrate a decreasing material difference and a coincident boundary.

    For the synthetic density 2(1-t) on [0,1] (Siegrist 2022, §5.24,
    https://stats.libretexts.org/@go/page/10364), 1 - 4t <= 0 keeps a
    triangle of base 3/4, area 9/16 and centroid 1/4 + (3/4)/3 = 1/2.
    A zero difference retains the full triangle with centroid 1/3.
    """
    probability, first = shape._get_cut_moments(
        np.array([[1.0, 0.0, 1.0]]),
        np.array([[-4.0, 0.0, 0.0]]),
        np.array([2.0]),
        np.array([-2.0]),
    )
    np.testing.assert_allclose(
        probability, [[9 / 16, 1, 0]], rtol=_RTOL, atol=0
    )
    np.testing.assert_allclose(first, [[9 / 32, 1 / 3, 0]], rtol=_RTOL, atol=0)


def _binary_flank():
    """Represent twelve particles with dry A, dry B and water in kg."""
    return shape._get_shape_packet(
        registry=np.array([1, 2]),
        density=np.array([1000.0, 2000.0]),
        row=np.array([0]),
        charge=np.array([0]),
        group=np.array([0]),
        mass=np.array([[[1, 2, 4], [3, 1, 1]]]) * 1e-18,
        count=np.array([[4.0, 8.0]]),
        draws=np.array([12]),
    )


def test_refined_intervals_conserve_local_species_and_water():
    """Split a synthetic flank into equal counts with unequal material kg.

    Particula contributors (2026), fixed steps with statistical particles
    https://github.com/uncscode/particula/blob/af46a56b2c66f3e037c6fa5c4ba0f17c0430da4e/docs/guide/processes/condensation.md#fixed-steps-with-statistical-particles

    The number measure is 24t dt on [0,1]. Four equal-count cells end
    at sqrt(k/4). Integrating t against that measure gives 8t³ at a
    boundary, so the three affine masses have exact local inventories.
    """
    refined = shape._refine_flanks(_binary_flank(), intervals=4)
    counts = refined["node_count"]
    np.testing.assert_allclose(counts.sum(axis=1), [3] * 4, rtol=_RTOL, atol=0)
    moment = 8 * np.diff(np.sqrt(np.arange(5) / 4) ** 3)
    expected = np.column_stack((3 + 2 * moment, 6 - moment, 12 - 3 * moment))
    inventory = np.einsum("ij,ijk->ik", counts, refined["node_mass"])
    np.testing.assert_allclose(inventory, expected * 1e-18, rtol=_RTOL, atol=0)


def test_unequal_rank_groups_preserve_conditional_composition():
    """Preserve mean chemistry on both sides of the subgroup mean mass.

    Particula contributors (2026), rank coarsening and conditional slopes
    https://github.com/uncscode/particula/blob/af46a56b2c66f3e037c6fa5c4ba0f17c0430da4e/docs/guide/processes/condensation.md#fixed-steps-with-statistical-particles

    For nine synthetic equiprobable ranks, species A has mean center 1/2
    and mean slope 1/20. Its mass in mean dry mass units is therefore
    X/2 + (X-1)/20 at relative mass X, with B carrying the remainder.
    Four groups cannot all have the same probability.
    """
    rank = np.arange(1, 10) / 10
    centers = np.column_stack((rank, 1 - rank))[None]
    slopes = np.column_stack((rank, -rank))[None] / 10
    center, slope, weights = shape._coarsen_ranks(centers, slopes, max_ranks=4)
    assert len(weights) == 4
    for mass in (0.5, 1.5):
        species = mass * center[0] + (mass - 1) * slope[0]
        expected_a = mass / 2 + (mass - 1) / 20
        np.testing.assert_allclose(
            weights @ species,
            [expected_a, mass - expected_a],
            rtol=_RTOL,
            atol=0,
        )


def test_dry_size_and_species_fraction_select_different_members():
    """Integrate species kg under two different cuts on a synthetic flank.

    Particula contributors (2026), continuous size and composition integrals
    https://github.com/uncscode/particula/blob/af46a56b2c66f3e037c6fa5c4ba0f17c0430da4e/docs/guide/processes/condensation.md#fixed-steps-with-statistical-particles
    https://github.com/uncscode/particula/blob/af46a56b2c66f3e037c6fa5c4ba0f17c0430da4e/docs/guide/data-model/construction.md#statistical-particle-storage

    Dry masses (1+2t, 2-t) in 1e-18 kg give volume 2+1.5t in 1e-21 m³.
    Volumes 2.375 and 3.125 cut at t = 1/4 and 3/4. Fraction <= 1/2
    selects t <= 1/3 for A and t >= 1/3 for B. With six represented
    members, integrating against 12t dt gives primitives 6t²+8t³ and
    12t²-4t³ for A and B. Water enters neither cut.
    """
    diameter = np.cbrt(6 * np.array([2.375, 3.125]) * 1e-21 / np.pi)
    curves = shape._get_shape_cdfs(
        _binary_flank(), diameter, np.array([0.5, 1.0]), np.array([0.5])
    )
    np.testing.assert_allclose(
        curves["number"], [3 / 8, 27 / 8], rtol=_RTOL, atol=0
    )
    np.testing.assert_allclose(
        curves["dry_mass"],
        np.array([19 / 16, 189 / 16]) * 1e-18,
        rtol=_RTOL,
        atol=0,
    )
    np.testing.assert_allclose(
        curves["species_by_size"],
        np.array([[1 / 2, 27 / 4], [11 / 16, 81 / 16]]) * 1e-18,
        rtol=_RTOL,
        atol=0,
    )
    np.testing.assert_allclose(
        curves["species_by_fraction"],
        np.array([[26 / 27, 14], [184 / 27, 8]]) * 1e-18,
        rtol=_RTOL,
        atol=0,
    )


def test_dry_diameter_uses_row_multiplicity_and_mass():
    """Weight synthetic wet particles by represented dry kg only.

    Particula contributors (2026), mass-weighted dry diameter contract
    https://github.com/uncscode/particula/blob/af46a56b2c66f3e037c6fa5c4ba0f17c0430da4e/particula/particles/_statistical/packet_ops.py#L288-L303

    For equal-density spheres, doubling dry diameter multiplies mass by
    eight. Two small members weighted by 3 and one large member weighted
    by 1/2 thus contribute dry mass in ratio 6:4, independent of water.
    """
    unit = 1500 * np.pi / 6 * (100e-9) ** 3
    packet = shape._get_shape_packet(
        registry=np.array([1]),
        density=np.array([1500.0]),
        row=np.array([0, 1]),
        charge=np.array([0, 0]),
        group=np.array([0, 1]),
        mass=np.array([[[0, 0], [1, 9]], [[0, 0], [8, 1]]]) * unit,
        count=np.array([[0.0, 2.0], [0.0, 1.0]]),
        draws=np.array([2, 1]),
    )
    diameter = packet_ops.get_mass_weighted_diameter(
        packet, np.array([3.0, 0.5])
    )
    np.testing.assert_allclose(diameter, 140e-9, rtol=_RTOL, atol=0)
