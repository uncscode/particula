"""Exact weighted Brownian laws and storage boundaries for size-first sampling."""

import numpy as np
import pytest
from particula.dynamics import (
    BrownianCoagulationStrategy,
    Coagulation,
    SedimentationCoagulationStrategy,
)
from particula.dynamics.coagulation._statistical_size_first import (
    BrownianSizeProposal,
    get_brownian_size_number_rate,
)
from particula.dynamics.coagulation.statistical_coagulation import (
    _get_pair_race,
)
from particula.dynamics.coagulation.tests.statistical_coagulation_test import (
    _inventory,
    _two_modes,
)
from particula.particles import StatisticalParticleBox, StatisticalParticleData
from particula.particles._statistical.condensation_shape import (
    _get_shape_packet,
)
from particula.particles.statistical_archive import (
    load_statistical_particles,
    save_statistical_particles,
)
from particula.particles.tests.statistical_particle_data_test import (
    _build_test_aerosol,
)


def _brownian(**controls):
    """Configure the native Brownian encounter law for size-first tests."""
    return Coagulation(
        BrownianCoagulationStrategy("particle_resolved"),
        statistical_sampler="size_first",
        **controls,
    )


def _midpoint(prefix, index):
    """Return a ticket for the midpoint of one interval in an inclusive CDF."""
    low = prefix[index - 1] if index else 0.0
    return (low + prefix[index]) / (2 * prefix[-1])


def test_ordered_proposal_recovers_each_unordered_pair_rate():
    """Verify every mark, including fractional cross, same-group and self pairs."""
    member_mass = np.array([[1, 3], [1.03, 3], [2, 0.04], [0.04, 65]]) * 1e-18
    count = np.array([0.3, 1.2, 0.6, 4.0])
    group = np.array([1, 1, 2, 3])
    charge = np.array([1, 1, -2, 3])
    density = np.array([1400.0, 1000.0])
    state = (member_mass, count, charge, group)
    proposal = BrownianSizeProposal.from_cohorts(
        member_mass, count, group, density, 280, 1e5, 0.8
    )
    first, second, amount, hazard = _get_pair_race(
        _brownian().coagulation_strategy, state, density, 280, 1e5, 0.8, 10
    )
    matrix = np.zeros((len(count), len(count)))
    matrix[first, second] = hazard
    matrix[second, first] = hazard
    assert get_brownian_size_number_rate(
        state, density, 280, 1e5, 0.8, 10
    ) == pytest.approx(-(amount @ hazard) / 0.8, rel=2e-14, abs=0)
    for left_bin, left_members in enumerate(proposal.bin_members):
        for right_bin, right_members in enumerate(proposal.bin_members):
            bin_index = left_bin * len(proposal.bin_members) + right_bin
            for left_offset, left in enumerate(left_members):
                for right_offset, right in enumerate(right_members):
                    tickets = [
                        _midpoint(proposal.pair_prefix, bin_index),
                        _midpoint(proposal.bin_prefixes[left_bin], left_offset),
                        _midpoint(
                            proposal.bin_prefixes[right_bin], right_offset
                        ),
                    ]
                    # Sum both ordered proposal paths for different members.
                    proposal_rate = (
                        proposal.bin_kernels[left_bin, right_bin]
                        * max(1, count[left])
                        * max(1, count[right])
                        / 0.8
                    )
                    expected = (
                        matrix[left, right]
                        / proposal_rate
                        / (1 if left == right else 2)
                    )
                    assert 0 <= expected <= 1 + 2e-14
                    if expected > 0:
                        actual = proposal.select(
                            [*tickets, expected * (1 - 1e-10)]
                        )
                        assert actual[:2] == (left, right)
                    if expected < 1 - 1e-10:
                        assert (
                            proposal.select([*tickets, expected + 1e-10])
                            is None
                        )


def test_first_collision_wait_matches_exponential_distribution():
    """At its continuum half-life, two members collide in half of seeded runs."""
    process = _brownian()
    initial = _two_modes([1, 1], buffer_capacity=0)
    duration = np.log(2) / (
        -process.rate(initial)[0] * initial.particles.volume[0]
    )
    collisions = 0
    for seed in range(256):
        aerosol = _build_test_aerosol(initial.particles.copy())
        aerosol.particles.boxes[0].rng[0] = seed
        process.execute(aerosol, duration)
        collisions += 2 - aerosol.particles.population.sum()
    assert abs(collisions - 128) <= 4 * np.sqrt(256 * 0.5**2)


def test_brownian_size_first_generations_archive_and_conservation(tmp_path):
    """A restarted trajectory retains subsequent marks and all material lanes."""
    process = _brownian()
    aerosol = _two_modes([14, 7], buffer_capacity=1)
    aerosol.particles.volume[0] = 1e-13
    original = _inventory(aerosol.particles)
    process.execute(aerosol, 1)
    assert 1 < aerosol.particles.population.sum() < 21
    path = tmp_path / "size-first.npz"
    save_statistical_particles(path, aerosol.particles)
    restarted = _build_test_aerosol(load_statistical_particles(path))
    for case in (aerosol, restarted):
        process.execute(case, 1e6)
        assert case.particles.population.sum() == 1
        np.testing.assert_allclose(
            _inventory(case.particles), original, rtol=1e-14, atol=0
        )
    for actual, expected in zip(
        aerosol.particles.boxes, restarted.particles.boxes, strict=True
    ):
        np.testing.assert_array_equal(actual.rng, expected.rng)
        for name, value in actual.packet.items():
            np.testing.assert_array_equal(value, expected.packet[name])


def test_proposal_limit_and_strategy_admission_are_transactional():
    """Reject a long proposal race or unavailable bound without publishing state."""
    aerosol = _two_modes([2, 2])
    original = aerosol.particles.boxes[0]
    with pytest.raises(RuntimeError, match="proposal budget"):
        _brownian(statistical_max_pair_evaluations=1).execute(aerosol, 1e20)
    assert aerosol.particles.boxes[0] is original
    assert original.rng[1] == original.clock == 0
    process = Coagulation(
        SedimentationCoagulationStrategy("particle_resolved"),
        statistical_sampler="size_first",
    )
    with pytest.raises(ValueError, match="requires the native Brownian"):
        process.execute(aerosol, 0)
    with pytest.raises(ValueError, match="statistical_sampler"):
        Coagulation(
            BrownianCoagulationStrategy("particle_resolved"),
            statistical_sampler="bad",
        ).rate(aerosol)


def test_broad_512_row_fit_advances_above_quadratic_cap():
    """Evolve 2,048 continuous cohorts under a 500-proposal work cap."""
    rows = np.arange(512)
    edge_group = np.repeat(rows, 4)
    dry = np.geomspace(1e-20, 1e-17, len(edge_group))
    lower = np.column_stack((dry, 0.1 * dry))
    packet = _get_shape_packet(
        np.array([0]),
        np.array([1400.0]),
        rows,
        np.zeros(len(rows), dtype=int),
        edge_group,
        np.stack((lower, 1.1 * lower), axis=1),
        np.tile([1 / 3, 2 / 3], (len(dry), 1)),
        np.ones(len(dry), dtype=int),
    )
    box = StatisticalParticleBox.from_packet(packet)
    particles = StatisticalParticleData(
        (box,), ("organic",), np.array([1e-10]), 512, 4
    )
    aerosol = _build_test_aerosol(particles)
    original = _inventory(particles)
    process = _brownian(statistical_max_pair_evaluations=500)
    with pytest.raises(OverflowError, match="pair budget"):
        process.rate(aerosol)
    process.execute(aerosol, 1.0)
    assert 0 < len(dry) - particles.population.sum() < 500
    np.testing.assert_allclose(
        _inventory(particles), original, rtol=2e-14, atol=0
    )


def test_exact_number_rate_includes_off_diagonal_tiles():
    """The bounded-memory rate covers all diagonal and cross-tile pairs."""
    generator = np.random.default_rng(74613)
    size = 267
    mass = np.exp(generator.uniform(np.log(1e-20), np.log(1e-17), (size, 3)))
    count = generator.uniform(0.2, 3, size)
    group = np.arange(size) // 3
    density = np.array([1300, 1800, 1000])
    state = (mass, count, np.zeros(size, dtype=int), group)
    budget = size * (size + 1) // 2
    _, _, amount, hazard = _get_pair_race(
        _brownian().coagulation_strategy,
        state,
        density,
        298.15,
        101325.0,
        0.5,
        budget,
    )
    exact = get_brownian_size_number_rate(
        state, density, 298.15, 101325.0, 0.5, budget
    )
    assert exact == pytest.approx(-(amount @ hazard) / 0.5, rel=2e-14, abs=0)


@pytest.mark.parametrize(
    "count,volume", [(1e160, 1e160), (1e210, 1e210), (1e160, 1.0)]
)
def test_number_rate_stays_intensive_for_large_parcels(count, volume):
    """Hold concentration and material law explicit without squaring the count."""
    from particula.dynamics.coagulation.brownian_kernel import (
        get_brownian_kernel_via_system_state,
    )
    from particula.dynamics.coagulation.statistical_coagulation import (
        StatisticalCoagulationLayout,
    )
    from particula.particles.tests.statistical_condensation_shape_test import (
        _one_flank,
    )

    fit = _one_flank()
    fit.boxes[0].weight[:] = count
    fit.volume[:] = volume
    aerosol = _build_test_aerosol(fit)
    mass, weights, _, group = StatisticalCoagulationLayout.from_particles(
        fit
    ).box_arrays(0)
    density = np.r_[fit.density, 1000.0]
    radius = np.cbrt((mass / density).sum(axis=1) * (3 / (4 * np.pi)))
    kernel = get_brownian_kernel_via_system_state(
        radius, mass.sum(axis=1), 290.0, 1e5
    )[0, 0]
    concentration = count / volume
    expected = -0.5 * kernel * concentration * concentration
    assert _brownian().rate(aerosol)[0] == pytest.approx(
        expected, rel=5e-15, abs=0
    )
    full_pairs = Coagulation(BrownianCoagulationStrategy("particle_resolved"))
    assert full_pairs.rate(aerosol)[0] == pytest.approx(
        expected, rel=5e-15, abs=0
    )
    _, _, _, event_rates = _get_pair_race(
        full_pairs.coagulation_strategy,
        (mass, weights, np.zeros_like(group), group),
        density,
        290.0,
        1e5,
        volume,
        1,
    )
    assert event_rates[0] == pytest.approx(-expected * volume, rel=5e-15, abs=0)
    proposal = BrownianSizeProposal.from_cohorts(
        mass, weights, group, density, 290, 1e5, volume
    )
    assert proposal.pair_prefix[-1] == pytest.approx(
        kernel * concentration * count, rel=5e-15, abs=0
    )


def test_full_pair_number_rate_can_outscale_extensive_event_frequency():
    """A finite concentration rate is independent of the total parcel size."""
    from particula.particles.tests.statistical_condensation_shape_test import (
        _one_flank,
    )

    fit = _one_flank()
    process = Coagulation(BrownianCoagulationStrategy("particle_resolved"))
    fit.boxes[0].weight[:] = 1e100
    fit.volume[:] = 1.0
    reference = process.rate(_build_test_aerosol(fit))[0]
    assert np.isfinite(reference) and reference < 0
    # Same concentration, but more than 1e308 collisions/s in this parcel.
    fit.boxes[0].weight[:] = 1e250
    fit.volume[:] = 1e150
    assert process.rate(_build_test_aerosol(fit))[0] == pytest.approx(
        reference, rel=5e-15, abs=0
    )


def test_unrepresentable_number_rate_is_rejected():
    """Surface out-of-range physical rates instead of returning infinity."""
    from particula.particles.tests.statistical_condensation_shape_test import (
        _one_flank,
    )

    fit = _one_flank()
    fit.boxes[0].weight[:] = 1e210
    with pytest.raises(ValueError, match="unrepresentable.*number rate"):
        _brownian().rate(_build_test_aerosol(fit))
