"""Independent number, size, and species-mass checks for populations."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from particula.particles import (
    ParticleData,
    create_lognormal_binned_particle_data,
)
from particula.particles.distribution_strategies import (
    ParticleResolvedSpeciatedMass,
    RadiiBasedMovingBin,
    SpeciatedMassMovingBin,
)
from particula.particles.properties.convert_size_distribution import (
    DNdlogDPtoPDFConversionStrategy,
    get_distribution_in_dn,
    get_pdf_distribution_in_pmf,
)
from particula.particles.properties.lognormal_size_distribution import (
    get_lognormal_pdf_distribution,
    get_lognormal_pmf_distribution,
    get_lognormal_sample_distribution,
)

_NANOMETRE = 1e-9
_ROUNDOFF = 2e-14  # Float64 rounding across a few arithmetic operations.


def test_lognormal_pdf_normalizes_each_mode_on_the_sampled_radius_interval():
    """Different clipped fractions must not change the input modal counts."""
    radii = _NANOMETRE * np.array([50.0, 80.0, 110.0, 170.0, 210.0, 270.0])
    scales = _NANOMETRE * np.array([60.0, 230.0])
    deviations = np.array([1.25, 1.45])
    counts = np.array([1.5e7, 6.0e7])
    # Lump the adjacent trapezoid panels onto each radius node by hand.
    widths = _NANOMETRE * np.array([15.0, 30.0, 45.0, 50.0, 50.0, 30.0])
    expected = np.zeros_like(radii)
    for scale, deviation, count in zip(scales, deviations, counts, strict=True):
        standardized_log_radius = np.log(radii / scale) / np.log(deviation)
        shape = np.exp(-(standardized_log_radius**2) / 2) / radii
        expected += count * shape / (widths @ shape)
    actual = get_lognormal_pdf_distribution(radii, scales, deviations, counts)
    assert_allclose(actual, expected, rtol=_ROUNDOFF, atol=0.0)


def test_lognormal_pdf_rejects_mismatched_mode_counts():
    """One count cannot silently broadcast over two modes."""
    with pytest.raises(ValueError, match="number_of_particles must match"):
        get_lognormal_pdf_distribution(
            np.array([1e-8, 1e-7]),
            np.array([3e-8, 6e-8]),
            np.array([1.2, 1.5]),
            np.array([100.0]),
        )


def test_lognormal_pmf_matches_log_radius_weights_on_a_geometric_grid():
    """Equal log-radius steps cancel the radial Jacobian in each bin weight."""
    radii = 50 * _NANOMETRE * 1.5 ** np.arange(5)
    scale = radii[2]
    deviation = 1.6
    count = 2.7e8
    log_offsets = np.arange(-2, 3) * np.log(1.5)
    relative_weights = np.exp(-0.5 * (log_offsets / np.log(deviation)) ** 2)
    expected = count * relative_weights / np.sum(relative_weights)
    actual = get_lognormal_pmf_distribution(
        radii, np.array([scale]), np.array([deviation]), np.array([count])
    )
    assert_allclose(actual, expected, rtol=_ROUNDOFF, atol=0.0)


def test_lognormal_sample_allocates_number_weights_independent_of_mode_order(
    monkeypatch,
):
    """Finite sample quotas follow modal number weights without end truncation."""
    scales = _NANOMETRE * np.array([50.0, 180.0, 600.0])
    deviations = np.array([1.2, 1.4, 1.5])
    counts = 1e6 * np.array([56.0, 15.0, 29.0])

    def labeled_radii(*, s, scale, size):
        return np.broadcast_to(scale, size).copy()

    monkeypatch.setattr("scipy.stats.lognorm.rvs", labeled_radii)
    for order in (np.array([0, 1, 2]), np.array([2, 0, 1])):
        sampled = get_lognormal_sample_distribution(
            scales[order], deviations[order], counts[order], 11
        )
        # The desired quotas are 6.16, 1.65 and 3.19 in original mode order.
        observed = [np.count_nonzero(sampled == radius) for radius in scales]
        assert_array_equal(observed, [6, 2, 3])
        assert sampled.size == 11


def test_sizer_log_density_integrates_over_base_ten_bin_intervals():
    """A geometric sizer grid gives equal d(log10 D) in every bin."""
    diameters = 70 * _NANOMETRE * 1.5 ** np.arange(4)
    log_density = np.array([[8e6, 0.0, 3e7, 2e7], [1e4, 4e7, 2e5, 7e7]])
    # Forward spacing is D/2 on this grid. The bin endpoints are 3D/4 and 5D/4.
    log_width = np.log10(5 / 3)
    expected_count = log_density * log_width
    assert_allclose(
        get_distribution_in_dn(diameters, log_density),
        expected_count,
        rtol=_ROUNDOFF,
        atol=0.0,
    )


def test_sizer_linear_density_preserves_count_in_each_irregular_bin():
    """Integrating a linear diameter density recovers the corresponding count."""
    diameters = _NANOMETRE * np.array([50.0, 70.0, 120.0, 160.0])
    # The last physical width extends the 40/50 width ratio one more interval.
    widths = _NANOMETRE * np.array([20.0, 50.0, 40.0, 32.0])
    count_density = np.array([1e3, 3e7, 0.0, 4e5])
    density = get_pdf_distribution_in_pmf(diameters, count_density)
    assert_allclose(density * widths, count_density, rtol=_ROUNDOFF, atol=0.0)
    assert_allclose(
        get_pdf_distribution_in_pmf(diameters, density, to_pdf=False),
        count_density,
        rtol=_ROUNDOFF,
        atol=0.0,
    )


def test_sizer_log_to_linear_density_obeys_diameter_unit_scaling():
    """A logarithmic spectrum is unit invariant; a linear PDF is per unit size."""
    diameters_nm = np.array([65.0, 85.0, 130.0, 190.0])
    spectrum = np.array([[3e4, 5e6, 0.0, 4e7], [1e7, 9e3, 5e6, 6e5]])
    strategy = DNdlogDPtoPDFConversionStrategy()
    per_nm = strategy.convert(diameters_nm, spectrum)
    per_metre = strategy.convert(diameters_nm * _NANOMETRE, spectrum)
    assert per_nm[0, 0] > 0
    assert_allclose(per_metre * _NANOMETRE, per_nm, rtol=_ROUNDOFF, atol=0.0)
    assert_allclose(
        strategy.convert(diameters_nm * _NANOMETRE, per_metre, inverse=True),
        spectrum,
        rtol=_ROUNDOFF,
        atol=0.0,
    )


def test_native_lognormal_inventory_matches_analytic_third_moment():
    """Sphere mass in a nonunit air volume follows the number-weighted R cubed."""
    scales = _NANOMETRE * np.array([65.0, 240.0])
    deviations = np.array([1.3, 1.5])
    number_density = np.array([8e8, 5e7])
    density = 1750.0  # kg/m³ of material
    volume = 0.17  # m³ of represented air
    # The fixed grid extends past nine log-space deviations of the
    # mass-weighted modes. Use an analytical moment, with margin for
    # quadrature on this grid; neither the far tails nor a sweep are needed.
    radii = np.geomspace(3e-9, 20e-6, 161)
    particles = create_lognormal_binned_particle_data(
        distribution_type="continuous_pdf",
        radius_bins=radii,
        mode=scales,
        geometric_standard_deviation=deviations,
        number_concentration=number_density,
        density=density,
        volume=volume,
    )
    radius_cubed = scales**3 * np.exp(4.5 * np.log(deviations) ** 2)
    expected_mass = (
        volume * density * (4 * np.pi / 3) * (number_density @ radius_cubed)
    )
    assert_allclose(
        particles.species_mass_inventory, [[expected_mass]], rtol=1e-8, atol=0.0
    )
    assert_allclose(
        particles.number_density,
        [sum(number_density)],
        rtol=_ROUNDOFF,
        atol=0.0,
    )


def test_radius_moving_bins_balance_signed_mass_with_an_empty_bin():
    """Volume changes account for condensate and evaporation only in active bins."""
    radii = _NANOMETRE * np.array([65.0, 150.0, 120.0])
    density = np.array([1050.0, 1800.0, 1400.0])
    concentration = np.array([2e6, 7e7, 0.0])
    sphere_mass = (4 * np.pi / 3) * radii**3 * density
    mass_change_fraction = np.array([0.25, -0.60, 0.0])
    applied_transfer = sphere_mass * concentration * mass_change_fraction
    nominal_transfer = applied_transfer.copy()
    nominal_transfer[2] = 2e-13
    updated_radii, updated_counts = RadiiBasedMovingBin().add_mass(
        radii, concentration, density, nominal_transfer
    )
    observed_transfer = (
        (4 * np.pi / 3)
        * (updated_radii**3 - radii**3)
        * density
        * updated_counts
    )
    assert_allclose(observed_transfer, applied_transfer, rtol=1e-13, atol=0.0)
    assert_allclose(updated_radii[2], radii[2], rtol=_ROUNDOFF, atol=0.0)
    assert_array_equal(updated_counts, concentration)


def test_speciated_moving_bins_cap_only_the_depleted_species():
    """A depleted component cannot evaporate mass from its neighbor."""
    masses = 1e-18 * np.array([[2.0, 3.0], [4.0, 1.0], [5.0, 6.0]])
    counts = np.array([2e6, 5e6, 0.0])
    transfer = 1e-12 * np.array([[-5.0, 2.0], [0.0, -2.0], [0.0, 0.0]])
    updated_mass, updated_counts = SpeciatedMassMovingBin().add_mass(
        masses, counts, np.array([1040.0, 1500.0]), transfer
    )
    expected_inventory = 1e-12 * np.array([[0.0, 8.0], [20.0, 3.0], [0.0, 0.0]])
    assert_allclose(
        updated_mass * updated_counts[:, None],
        expected_inventory,
        rtol=_ROUNDOFF,
        atol=0.0,
    )
    assert_array_equal(updated_mass[2], masses[2])
    assert_array_equal(updated_counts, counts)


def test_resolved_monocomponent_evaporation_removes_only_depleted_slots():
    """A resolved slot with zero remaining mass no longer represents particles."""
    masses = 1e-18 * np.array([4.0, 2.0, 0.0, 8.0])
    counts = np.array([2e6, 5e6, 0.0, 7e6])
    transfer = np.array([-masses[0] * counts[0], -5e-12, 0.0, -60e-12])
    updated_mass, updated_counts = ParticleResolvedSpeciatedMass().add_mass(
        masses, counts, np.array([1200.0]), transfer
    )
    assert_allclose(
        updated_mass, [0.0, 1e-18, 0.0, 0.0], rtol=_ROUNDOFF, atol=0.0
    )
    assert_array_equal(updated_counts, [0.0, 5e6, 0.0, 0.0])


def test_particle_mass_fractions_reconstruct_each_species_in_each_slot():
    """Composition depends on mass, independently of material density or count."""
    masses = 1e-18 * np.array(
        [
            [[1.0, 3.0, 0.0], [0.0, 0.0, 0.0]],
            [[4.0, 0.0, 1.0], [8.0, 1e-6, 1.0]],
        ]
    )
    particles = ParticleData(
        masses=masses,
        population=np.array([[1e5, 0.0], [5e7, 1e4]]),
        density=np.array([1800.0, 900.0, 1200.0]),
        volume=np.array([0.2, 3.0]),
        charge=np.zeros((2, 2)),
        distribution_type="particle_resolved",
    )
    expected = np.array(
        [
            [[0.25, 0.75, 0.0], [0.0, 0.0, 0.0]],
            [[0.8, 0.0, 0.2], [8 / 9.000001, 1e-6 / 9.000001, 1 / 9.000001]],
        ]
    )
    assert_allclose(
        particles.mass_fractions, expected, rtol=_ROUNDOFF, atol=0.0
    )
