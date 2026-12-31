"""Analytical checks for the Coulomb collision limits and contact energy."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from particula import citations, particles
from particula.particles.properties.coulomb_enhancement import (
    get_coulomb_continuum_limit,
    get_coulomb_kinetic_limit,
)
from scipy.constants import elementary_charge, epsilon_0, k


def test_coulomb_contact_energy_uses_sign_and_pair_separation():
    """The contact potential is symmetric and vanishes for a neutral partner."""
    radius = np.array([30e-9, 90e-9, 300e-9])
    charge = np.array([-3.0, 5.0, 0.0])
    temperature = 280.0
    with citations.collect() as run:
        result = particles.get_coulomb_enhancement_ratio(
            radius, charge, temperature
        )
    # Cular, slide 17. The gas factor stays fixed even at 280 K.
    energy_scale = elementary_charge**2 / (4 * np.pi * epsilon_0 * 1.000530569)
    thermal_energy = k * temperature
    # At contact the unlike pair is 120 nm apart, with sign opposite to the
    # self pairs of separations 60 and 180 nm. No pair reaches the lower clip.
    signed_pairs_per_metre = 1e9 * np.array(
        [[-9 / 60, 15 / 120, 0.0], [15 / 120, -25 / 180, 0.0], [0.0, 0.0, 0.0]]
    )
    assert_allclose(
        result,
        signed_pairs_per_metre * energy_scale / thermal_energy,
        rtol=2e-14,
        atol=0.0,
    )

    (snapshot,) = run.cite().snapshots()
    assert snapshot.data()["observed"] == ["particle.coulomb.potential.numpy"]


def test_supplied_potential_credits_only_the_requested_limit():
    """The two limits agree at neutrality and differ away from it."""
    x = np.log(2.0)
    phi = np.array([-x, 0.0, x])
    with citations.collect() as ballistic:
        kinetic = particles.get_coulomb_kinetic_limit(phi)
    assert_allclose(kinetic, [0.5, 1, 1 + x], rtol=2e-14, atol=0)
    (snapshot,) = ballistic.cite().snapshots()
    assert snapshot.data()["observed"] == ["particle.coulomb.kinetic.numpy"]

    with citations.collect() as diffusive:
        continuum = particles.get_coulomb_continuum_limit(phi)
    assert_allclose(continuum, [x, 1, 2 * x], rtol=2e-14, atol=0)
    (snapshot,) = diffusive.cite().snapshots()
    assert snapshot.data()["observed"] == ["particle.coulomb.continuum.numpy"]


def test_no_credit_for_invalid_or_empty_pairs():
    """Rejection and empty results supply no collision evidence."""
    with citations.collect() as run:
        with pytest.raises(ValueError, match="nonnegative"):
            particles.get_coulomb_enhancement_ratio(-1e-7)
        with pytest.raises(ValueError, match="finite"):
            particles.get_coulomb_kinetic_limit(np.inf)
        assert particles.get_coulomb_continuum_limit(np.array([])).size == 0
    assert run.cite().snapshots() == ()


def test_clipping_does_not_qualify_a_singular_contact():
    """The finite floor can conceal a division by zero at contact."""
    with citations.collect() as run:
        with pytest.warns(RuntimeWarning, match="divide by zero"):
            result = particles.get_coulomb_enhancement_ratio(
                np.array([0.0]), np.array([1.0])
            )
    assert result[0, 0] == -200
    assert run.cite().snapshots() == ()


def test_integer_pair_arithmetic_must_fit_before_contact_credit():
    """The signed product and radius sum can wrap before float conversion."""
    ratio = particles.get_coulomb_enhancement_ratio
    radii = np.full(2, 100e-9)
    charges = np.array([12, -12], dtype=np.int8)
    large_radius = np.array([64], dtype=np.int8)
    with citations.collect() as unsafe:
        product = ratio(radii, charges)
        distance = ratio(large_radius, np.array([1]))
    np.testing.assert_array_equal(product, ratio(radii, charges), strict=True)
    np.testing.assert_array_equal(
        distance, ratio(large_radius, np.array([1])), strict=True
    )
    assert unsafe.cite().snapshots() == ()

    safe = np.array([11, -11], dtype=np.int8)
    with citations.collect() as run:
        result = ratio(radii, charge=safe)
    assert_allclose(result, ratio(radii, safe.astype(float)), rtol=2e-14)
    (snapshot,) = run.cite().snapshots()
    assert snapshot.data()["observed"] == ["particle.coulomb.potential.numpy"]


@pytest.mark.parametrize(
    "limit, unsafe, safe, method",
    [
        (particles.get_coulomb_kinetic_limit, 127, -128, "kinetic"),
        (particles.get_coulomb_continuum_limit, -128, 127, "continuum"),
    ],
)
def test_integer_limit_credit_depends_on_the_operation(
    limit, unsafe, safe, method
):
    """Adding one and negating have different unsafe endpoints."""
    potential = np.array([unsafe], dtype=np.int8)
    with citations.collect() as wrapped:
        result = limit(coulomb_potential=potential)
    np.testing.assert_array_equal(result, limit(potential), strict=True)
    assert wrapped.cite().snapshots() == ()

    with citations.collect() as run:
        result = limit(np.array([safe], dtype=np.int8))
    assert_allclose(result, limit(np.array([float(safe)])), rtol=2e-14, atol=0)
    (snapshot,) = run.cite().snapshots()
    assert snapshot.data()["observed"] == [f"particle.coulomb.{method}.numpy"]


def test_coulomb_kinetic_limit_resolves_strong_repulsion():
    """The ballistic barrier gives Boltzmann suppression even far below 1."""
    potential = np.array([-45.0, -12.0, 0.0, 12.0, 45.0])
    expected = [np.exp(-45), np.exp(-12), 1.0, 13.0, 46.0]
    assert_allclose(
        get_coulomb_kinetic_limit(potential), expected, rtol=2e-14, atol=0.0
    )


def test_repeated_kinetic_call_keeps_underflow_callback_isolated():
    """Deliver the callback without counting its diagnostic calculation."""
    contacts = []

    def diagnostic(error, flag):
        contacts.append(particles.get_coulomb_enhancement_ratio(1e-7))

    with citations.collect() as run:
        assert particles.get_coulomb_kinetic_limit(0.0) == 1
        with np.errstate(under="call", call=diagnostic):
            assert particles.get_coulomb_kinetic_limit(-1000.0) == 0
    assert contacts == [0.0]
    (snapshot,) = run.cite().snapshots()
    assert snapshot.data()["observed"] == ["particle.coulomb.kinetic.numpy"]


def test_subnormal_continuum_limit_avoids_underflow_callbacks():
    """A scalar libm expm1 can signal underflow even when it returns its input."""
    contacts = []

    def diagnostic(error, flag):
        contacts.append(particles.get_coulomb_enhancement_ratio(1e-7))

    limit = particles.get_coulomb_continuum_limit
    potentials = [1e-310, -1e-310, 5e-324, -5e-324]
    with citations.collect() as run:
        assert limit(0.0) == 1.0
        with np.errstate(under="call", call=diagnostic):
            for potential in potentials:
                assert limit(potential) == 1.0
    (snapshot,) = run.cite().snapshots()
    assert snapshot.data()["observed"] == ["particle.coulomb.continuum.numpy"]
    assert contacts == []

    with np.errstate(under="raise"):
        for potential in potentials:
            assert limit(potential) == 1.0
        mixed = np.array([*potentials, 0.0, np.log(2.0)])
        assert_allclose(limit(mixed), [1.0] * 5 + [2 * np.log(2.0)], rtol=3e-16)


def test_continuum_limit_resolves_both_sides_of_neutrality():
    """The first omitted series term is -Ψ⁴/720, below float64 precision."""
    phi = np.array([-1e-6, -2e-16, 0.0, 1e-16, 1e-6])
    expected = 1.0 + phi / 2.0 + phi**2 / 12.0
    factors = particles.get_coulomb_continuum_limit(phi)
    assert factors.shape == phi.shape
    assert factors[2] == 1.0
    assert_allclose(factors, expected, rtol=3e-16, atol=0.0)
    for potential, target in zip(phi, expected, strict=True):
        factor = particles.get_coulomb_continuum_limit(float(potential))
        assert isinstance(factor, np.ndarray) and factor.shape == ()
        assert_allclose(factor, target, rtol=3e-16, atol=0.0)


def test_continuum_limit_preserves_exponential_cap():
    """Only the exponent saturates, even beyond the float64 exp range."""
    cap = np.exp(np.log(np.finfo(np.float64).max))
    phi = np.array([-1000.0, -200.0, 1000.0])
    expected = [1000.0 / cap, 200.0 * np.exp(-200.0), 1000.0]
    assert_allclose(
        particles.get_coulomb_continuum_limit(phi), expected, rtol=2e-15, atol=0
    )


def test_coulomb_continuum_limit_obeys_attraction_repulsion_identity():
    """Changing the sign of the potential adds a Boltzmann factor to the flux."""
    potential = np.array([0.4, np.log(2), 1.3])
    attraction = get_coulomb_continuum_limit(potential)
    repulsion = get_coulomb_continuum_limit(-potential)
    assert_allclose(
        repulsion / attraction, np.exp(-potential), rtol=2e-14, atol=0.0
    )
    assert_allclose(attraction[1], 2 * np.log(2), rtol=2e-14, atol=0.0)
