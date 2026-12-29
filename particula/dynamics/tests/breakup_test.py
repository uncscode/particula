"""Independent moment and finite-step checks for discrete breakup."""

from math import erf, pi, sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from particula import Aerosol
from particula.dynamics import Breakup
from particula.dynamics.tests.dilution_test import _make_aerosol
from particula.particles import ParticleData
from particula.runnable import RunnableABC


def _state(mass, counts, volumes=(1.0,)) -> Aerosol:
    """Give each box a grid with a 1:3 mixture and known extensive counts."""
    boxes = len(volumes)
    aerosol = _make_aerosol(n_boxes=boxes)
    population = np.broadcast_to(counts, (boxes, len(mass))).astype(float)
    aerosol.particles = ParticleData(
        masses=np.tile(np.outer(mass, [0.25, 0.75]), (boxes, 1, 1)),
        population=population,
        charge=np.zeros_like(population),
        density=np.array([1100.0, 1300.0]),
        volume=np.array(volumes),
        distribution_type="discrete",
    )
    return aerosol


def _binary(mass, rates):
    return Breakup(
        mass=mass,
        breakup_rate=rates,
        daughter_density=lambda m, parent: 2 / parent,
    )


def test_piecewise_projection_and_inventory():
    """Integrate a nonuniform three-piece law over two half intervals."""
    mass = np.array([1e-18, 2e-18])
    aerosol = _state(mass, [[4, 8], [0, 2]], (0.25, 5.0))
    particles = aerosol.particles
    storage = particles.population
    initial = particles.species_mass_inventory
    gas = aerosol.gas.concentration.copy()
    process = Breakup(
        mass=mass,
        breakup_rate=[0.0, 0.5],
        daughter_density=lambda m, parent: 6 * (1 - m / parent) / parent,
    )
    assert isinstance(process, RunnableABC)
    # With u=m/M, integral of 6(1-u) below 1/2 gives 9/4 pieces
    # and 1/2 of M. The remaining 3/4 piece and 1/2 M require
    # 1/2 piece at M/2 and 1/4 at M, per parent removed.
    expected = np.array([[2, -3], [0.5, -0.75]])
    assert_allclose(process.rate(aerosol), expected / particles.volume[:, None])
    assert process.fines_number.size == 0
    assert_array_equal(storage, [[4, 8], [0, 2]])
    assert process.execute(aerosol, 2.0) is aerosol
    assert particles.population is storage
    assert_allclose(storage, [[8, 2], [1, 0.5]], rtol=1e-14)
    assert_allclose(process.fines_number, [18, 4.5], rtol=1e-14)
    assert_allclose(process.fines_mass, [8e-18, 2e-18], rtol=1e-14)
    assert_allclose(
        particles.species_mass_inventory
        + np.outer(process.fines_mass, [0.25, 0.75]),
        initial,
        rtol=1e-14,
    )
    assert_array_equal(aerosol.gas.concentration, gas)


def test_minimum_mass_and_repeated_steps():
    """Every daughter from the smallest bin becomes a fine exactly once."""
    aerosol = _state([1e-15], [8])
    process = _binary([1e-15], [1])
    process.execute(aerosol, 1.0, sub_steps=2)
    assert_allclose(aerosol.particles.population, [[2]])
    assert_allclose(process.fines_number, [12])
    assert_allclose(process.fines_mass, [6e-15])
    process.fines_number[:] = 0
    process.fines_mass[:] = 0
    process.execute(aerosol, 0.0)
    process.execute(aerosol, 1.0)
    assert_array_equal(aerosol.particles.population, [[0]])
    assert_allclose(process.fines_number, [16])
    assert_allclose(process.fines_mass, [8e-15])


def _cuts(grid, cuts, step):
    """Start with one parent of mass 1 pg and B0 = 1/s."""
    mass = grid * 1e-15
    aerosol = _state(mass, np.zeros_like(grid))
    aerosol.particles.population[0, -1] = 1
    process = _binary(mass, grid)
    process.execute(aerosol, cuts, sub_steps=round(cuts / step))
    counts = aerosol.particles.population[0]
    held = aerosol.particles.species_mass_inventory.sum() / mass[-1]
    assert_allclose(held + process.fines_mass.item() / mass[-1], 1, rtol=2e-13)
    return counts, held, process.fines_number.item()


@pytest.mark.parametrize("cuts", [1, 4, 10])
def test_binary_count_converges_as_cutoff_falls(cuts):
    """Eq. 5.5.2.5 counts even sub-cutoff descendants in the continuum."""
    errors = []
    for cutoff in (1e-2, 1e-4, 1e-7):
        counts, _, fines = _cuts(np.geomspace(cutoff, 1, 64), cuts, 0.1)
        errors.append(1 + cuts - counts.sum())
        # The ledger counts first crossings only.
        assert counts.sum() < counts.sum() + fines <= 1 + cuts + 1e-13
    assert errors[0] > errors[1] > errors[2] > 0
    assert errors[2] < 2e-5


def test_binary_size_distribution_converges_under_grid_refinement():
    """Test an interior threshold, independent of the numerical cutoff."""
    cuts = 4
    x = 0.25
    expected = np.exp(-x * cuts) * (1 + cuts * (1 - x))
    errors = []
    for intervals in (16, 64, 256):
        grid = np.arange(intervals // 16, intervals + 1) / intervals
        counts, _, _ = _cuts(grid, cuts, 0.025)
        errors.append(abs(counts[grid > x].sum() - expected))
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 0.02


@pytest.mark.parametrize("cuts", [10, 99, 150])
def test_binary_cutoff_converges_in_time(cuts):
    """Eq. 5.5.3.1 predicts a peak near 37 pieces and 74% mass at 99 cuts."""
    x = 0.01
    expected = np.exp(-x * cuts) * np.array(
        [1 + cuts * (1 - x), 1 + cuts * x * (1 - x)]
    )
    errors = []
    for step in (1.0, 0.25):
        counts, held, _ = _cuts(np.geomspace(x, 1, 40), cuts, step)
        seen = np.array([counts.sum(), held])
        errors.append(abs(seen - expected))
    assert np.all(errors[1] < errors[0])
    assert_allclose(seen, expected, rtol=0.003)


def test_gross_loss_rejected_before_gain_or_commit():
    """Same-bin remnants could hide overdraw if only net loss were checked."""
    aerosol = _state([1, 2], [0, 8])
    process = _binary([1, 2], [0, 1])
    process.execute(aerosol, 0.5)
    saved = aerosol.particles.population.copy()
    fines = process.fines_number, process.fines_mass
    with pytest.raises(ValueError, match="exhaust"):
        process.execute(aerosol, 2.1, sub_steps=2)
    assert_array_equal(aerosol.particles.population, saved)
    assert_array_equal((process.fines_number, process.fines_mass), fines)


@pytest.mark.parametrize(
    ("mass", "rates"),
    [
        ([], []),
        ([0], [0]),
        ([1, 1], [0, 0]),
        ([2, 1], [0, 0]),
        ([np.inf], [1]),
        ([1], [-1]),
        ([1], [np.nan]),
        ([1, 2], [1]),
        ([1], [True]),
        ([1], np.ma.array([1], mask=True)),
    ],
)
def test_invalid_grid_or_rates(mass, rates):
    """Reject nonphysical or ambiguous inputs before building yields."""
    with pytest.raises(ValueError):
        _binary(mass, rates)


@pytest.mark.parametrize("value", [np.inf, np.nan, -1, 0, 1e18, [2e18], 2j])
def test_invalid_law(value):
    """In particular a unit-normalized probability loses half the mass."""
    with pytest.raises(ValueError, match="daughter_density"):
        Breakup(
            mass=[1e-18],
            breakup_rate=[1],
            daughter_density=lambda m, parent: value,
        )


@pytest.mark.parametrize("fault", ["charged", "resolved", "grid", "mixture"])
def test_second_box_rejection_is_atomic(fault):
    """Reject unsupported populations without updating either box."""
    aerosol = _state([1, 2], [1, 1], (0.25, 2.0))
    process = _binary([1, 2], [1, 1])
    p = aerosol.particles
    if fault == "charged":
        p.charge[1, 0] = 1
    elif fault == "resolved":
        p.distribution_type = "particle_resolved"
    elif fault == "grid":
        p.masses[1] *= 2
    else:
        p.masses[1, 1] = [1, 1]
    with pytest.raises(ValueError):
        process.execute(aerosol, 0.5)
    assert_array_equal(p.population, np.ones((2, 2)))
    assert process.fines_mass.size == 0


def test_sequence_keeps_fines_and_rejects_changed_composition():
    """A sequence calls the same owner again for every substep."""
    aerosol = _state([1, 2], [4, 8])
    process = _binary([1, 2], [1, 0])
    inactive = _binary([1, 2], [0, 0])
    (process | inactive).execute(aerosol, 1.0, sub_steps=2)
    assert_array_equal(aerosol.particles.population, [[1, 8]])
    assert_allclose(process.fines_number, [6])
    assert_allclose(process.fines_mass, [3])
    assert_array_equal(inactive.fines_mass, [0])
    aerosol.particles.masses[:] = aerosol.particles.masses[..., ::-1]
    with pytest.raises(ValueError, match="composition"):
        process.execute(aerosol, 1.0)
    assert_array_equal(aerosol.particles.population, [[1, 8]])
    assert_allclose(process.fines_mass, [3])


def test_overflow_in_last_box_preserves_all_counts_and_fines():
    """A failed numerical update cannot publish even the first box."""
    aerosol = _state([1e-18], [[1], [1e308]], (0.5, 2.0))
    process = _binary([1e-18], [1])
    with pytest.raises(FloatingPointError):
        process.execute(aerosol, 1.0)
    assert_array_equal(aerosol.particles.population, [[1], [1e308]])
    assert process.fines_mass.size == 0


def test_light_fine_mode_has_an_independent_number_moment():
    """A whole piece can hide below the mass tolerance in a smooth law."""
    mass = np.array([1e-18, 1e-16])
    scale = 1e-13

    def density(m, parent):
        # Exponential tail above the smallest bin is below float64 range.
        return (2 * (1 - scale) + np.exp(-m / parent / scale) / scale) / parent

    process = Breakup(
        mass=mass,
        breakup_rate=[0, 1],
        daughter_density=density,
        daughter_yield=np.full(2, 3 - 2 * scale),
    )
    aerosol = _state(mass, [0, 1])
    process.execute(aerosol, 1.0)
    x = mass[0] / mass[1]
    assert_allclose(process.fines_number, [1 + 2 * x * (1 - scale)], rtol=1e-12)
    assert_allclose(
        process.fines_mass, [mass[1] * (scale + x**2 * (1 - scale))], rtol=1e-12
    )


def test_yield_check_rejects_wrong_count_despite_mass_closure():
    """Require the independently supplied number of daughters per parent."""
    with pytest.raises(ValueError, match="daughter_yield"):
        Breakup(
            mass=[1e-18, 1e-16],
            breakup_rate=[1, 1],
            daughter_density=lambda m, parent: 2 / parent,
            daughter_yield=[2, 3],
        )


def test_rate_normalizes_before_projecting_large_populations():
    """The box total of new pieces can exceed the range of its density."""
    mass = [1e-18, 1e-16]
    aerosol = _state(mass, [0, 1e308], (2.0,))
    process = Breakup(
        mass=mass,
        breakup_rate=[0, 1],
        daughter_density=lambda m, parent: 6 * (1 - m / parent) / parent,
    )
    # Integrating 6(1-u)^2/(1-x) from x=0.01 to 1 gives 2(1-x)^2.
    assert_allclose(process.rate(aerosol)[0, 0], 9.801e307, rtol=1e-14)


@pytest.mark.parametrize("sigma", [0.01, 0.1, 0.25])
def test_symmetric_gaussian_daughters(sigma):
    """A truncated symmetric law puts half its count below half mass."""
    normalizer = sqrt(2 * pi) * sigma * erf(0.5 / (sqrt(2) * sigma))

    def density(m, parent):
        u = (m / parent - 0.5) / sigma
        return 2 * np.exp(-0.5 * u**2) / (normalizer * parent)

    mass = [1e-18, 2e-18]
    process = Breakup(
        mass=mass,
        breakup_rate=[1, 1],
        daughter_density=density,
        daughter_yield=[2, 2],
    )
    aerosol = _state(mass, [1, 1])
    process.execute(aerosol, 1.0)
    assert_allclose(process.fines_number, [3], rtol=1e-12)
    assert_allclose(aerosol.particles.population.sum(), 1, rtol=1e-12)


def test_integrable_power_law_near_zero():
    """Integrate 1.5/sqrt(m M) all the way down to zero."""
    mass = [1e-18, 4e-18]
    process = Breakup(
        mass=mass,
        breakup_rate=[1, 1],
        daughter_density=lambda m, parent: 1.5 / np.sqrt(m * parent),
        daughter_yield=[3, 3],
    )
    aerosol = _state(mass, [0, 1])
    process.execute(aerosol, 1.0)
    assert_allclose(process.fines_number, [1.5], rtol=1e-12)
    assert_allclose(process.fines_mass, [0.5e-18], rtol=1e-12)


@pytest.mark.parametrize(
    ("count", "volume", "rate", "expected"),
    [
        (1e308, 0.25, 0.1, -4e307),
        (1e308, 0.25, 0, 0),
        (1e-100, 1e270, 1e300, -1e-70),
        (1e308, 100.0, 10.0, -1e307),
    ],
)
def test_rate_avoids_intermediate_range_loss(count, volume, rate, expected):
    """An intermediate product or quotient may not fit in float64."""
    aerosol = _state([1e-18], [count], (volume,))
    process = _binary([1e-18], [rate])
    assert_allclose(process.rate(aerosol), [[expected]], rtol=1e-14, atol=0)


def test_net_rate_fits_even_when_event_density_overflows():
    """Half of the binary yield returns to the upper bin by projection."""
    mass = [1e-18, 2e-18]
    aerosol = _state(mass, [0, 1e308], (0.5,))
    process = _binary(mass, [0, 1])
    assert_allclose(process.rate(aerosol), [[1e308, -1e308]], rtol=1e-14)
    aerosol.particles.volume[:] = 0.1
    with pytest.raises(FloatingPointError):
        process.rate(aerosol)


def test_tiny_breakup_fraction_still_produces_measurable_pieces():
    """The fraction underflows in float64 but the event count does not."""
    mass = [1e-18, 2e-18]
    aerosol = _state(mass, [0, 1e308])
    process = _binary(mass, [0, 1e-250])
    process.execute(aerosol, 1e-100)
    assert_allclose(aerosol.particles.population[0, 0], 5e-43, rtol=1e-14)
    assert_allclose(process.fines_number, [1e-42], rtol=1e-14)
    assert_allclose(process.fines_mass, [5e-61], rtol=1e-14)


def test_empty_bin_overdraw_and_initial_zero_step():
    """All bins share the Euler bound, even before the first positive step."""
    aerosol = _state([1, 2], [0, 1])
    process = _binary([1, 2], [1e308, 0])
    process.execute(aerosol, 0.0)
    assert process.fines_number.size == process.fines_mass.size == 0
    with pytest.raises(ValueError, match="exhaust"):
        process.execute(aerosol, 10.0)
    assert_array_equal(aerosol.particles.population, [[0, 1]])
    assert process.fines_mass.size == 0


@pytest.mark.parametrize("exponent", [-0.9, -0.99, -1.0, -1.5])
def test_reject_unresolved_or_divergent_number_near_zero(exponent):
    """A finite first moment does not ensure a resolved number integral."""
    with pytest.raises(ValueError, match="count near zero"):
        Breakup(
            mass=[1e-18],
            breakup_rate=[1],
            daughter_density=lambda m, parent: (
                (exponent + 2) * (m / parent) ** exponent / parent
            ),
        )


def test_rate_combines_parents_before_rounding_overflow():
    """A density loss larger than float64 can be offset by daughters."""
    mass = [1e-18, 2e-18]
    aerosol = _state(mass, [1e308, 1e308], (0.5,))
    process = _binary(mass, [1, 1])
    assert_allclose(process.rate(aerosol), [[-1e308, -1e308]], rtol=1e-14)


def test_fines_fit_even_when_event_count_underflows():
    """The number integral can amplify a very small event count."""
    mass = [1e-18]
    pieces = 2.0**62
    process = Breakup(
        mass=mass,
        breakup_rate=[1e-230],
        daughter_density=lambda m, parent: (
            np.exp(-pieces * (m / parent)) * pieces**2 / parent
        ),
        daughter_yield=[pieces],
    )
    process.execute(_state(mass, [1]), 1e-100)
    assert_allclose(process.fines_number, [4.61168601843e-312], rtol=1e-11)


def test_rate_resolves_almost_complete_same_bin_return():
    """Uniform binary breakup returns 1 - m_small / M to its parent bin."""
    mass = [1e-24, 1e-8]
    count = 1.5 * 2**40
    process = _binary(mass, [0, 1])
    aerosol = _state(mass, [0, count])
    expected = -count * mass[0] / mass[1]
    assert_allclose(process.rate(aerosol)[0, 1], expected, rtol=1e-14)


def test_subnormal_tail_and_ordinary_bins_share_one_step():
    """Tiny parents can break while a separate larger count evolves."""
    mass = [1e-18, 2e-18]
    process = _binary(mass, [1, 1])
    aerosol = _state(mass, [1, 1e-320])
    assert_allclose(process.rate(aerosol), [[-1, -5e-321]], rtol=1e-12)
    process.execute(aerosol, 1.0)
    assert_allclose(
        aerosol.particles.population, [[5e-321, 5e-321]], rtol=1e-12
    )
    assert_allclose(process.fines_number, [2])
