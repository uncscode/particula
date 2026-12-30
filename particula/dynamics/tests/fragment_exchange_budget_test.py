"""Analytical budgets for synthetic, discrete CPU populations."""

import numpy as np
from numpy.testing import assert_allclose
from particula.dynamics import Breakup, SurfaceParticleExchange
from particula.dynamics.breakup import _yields
from particula.dynamics.surface_particle_exchange import _advance
from particula.dynamics.tests.breakup_test import _state

# Polynomial quadrature, short sums and exponentials in binary64. No absolute
# floor, since even a whole missing fragment can weigh less than 1e-17 kg.
_RTOL = 2e-14
_MASS = 1e-18 * np.array([1, 2, 4])  # kg


def test_quadratic_daughters_on_unequal_mass_intervals():
    """Project each interval by its two moments, including the shared node.

    Particula contributors (2026), Break particles into smaller pieces
    https://github.com/uncscode/particula/blob/56bc9b858b56065d76dd801661acaa744dc6c691/docs/guide/processes/index.md#break-particles-into-smaller-pieces

    For synthetic u=m/M with 12u(1-u) pieces per unit u, cumulative count
    and mass fraction are 6u²-4u³ and 4u³-3u⁴. For M=4 mass units the
    intervals [1,2] and [2,4] contain 11/16 and 1 pieces weighing 67/64
    and 11/4 units. Solving L+R=count and aL+bR=mass on each [a,b]
    gives (21,23)/64 and (5,3)/8. At M=2 the one resolved piece weighs
    2(1-5/16)=11/8 units, split as (5,3)/8 pieces. At M=1 both pieces
    are fines. No daughter can be heavier than its parent.
    """
    resolved, fines = _yields(
        _MASS, lambda m, parent: 12 * (m / parent) * (1 - m / parent) / parent
    )
    assert_allclose(
        resolved,
        np.array([[0, 40, 21], [0, 24, 63], [0, 0, 24]]) / 64,
        rtol=_RTOL,
        atol=0,
    )
    assert_allclose(
        fines,
        [[2, 1, 5 / 16], [1e-18, 5 / 8 * 1e-18, 13 / 256 * 4e-18]],
        rtol=_RTOL,
        atol=0,
    )


def _uniform_breakup(rates):
    """Use uniform binary cuts with a constant density in pieces per kg."""
    return Breakup(
        mass=_MASS,
        breakup_rate=rates,
        daughter_density=lambda m, parent: 2 / parent,
    )


def test_simultaneous_birth_and_loss_rates():
    """Count births from both larger parents before normalizing by volume.

    Gabriel and Salvarani (2014), fragmentation operator, Eq. 2 in
    https://arxiv.org/pdf/1309.2480v3 (2016). Their kernel includes the rate.
    https://doi.org/10.1016/j.aml.2013.08.001
    Particula contributors (2026), discrete projection and rate units
    https://github.com/uncscode/particula/blob/56bc9b858b56065d76dd801661acaa744dc6c691/docs/guide/processes/index.md#break-particles-into-smaller-pieces

    Synthetic uniform cuts give each endpoint half the pieces in a span.
    Per burst, resolved gains at masses (1,2,4) are (0,0,0), (1,1,0)/2
    or (1,3,2)/4. Subtract one parent per burst. The two boxes have
    (2,5,4) and (4,1,2) bursts/s, in 0.25 and 5 m³ respectively.
    """
    sample = _state(_MASS, [[10, 15, 8], [20, 3, 4]], (0.25, 5.0))
    process = _uniform_breakup([1 / 5, 1 / 3, 1 / 2])
    assert_allclose(
        process.rate(sample), [[6, 2, -8], [-0.6, 0.2, -0.2]], rtol=_RTOL
    )


def test_descendants_wait_until_the_next_substep():
    """Use two generations of synthetic uniform binary breakup.

    Particula contributors (2026), explicit Euler rule and mass projection
    https://github.com/uncscode/particula/blob/56bc9b858b56065d76dd801661acaa744dc6c691/docs/guide/processes/index.md#break-particles-into-smaller-pieces

    Each half second removes all small and large parents and half the
    middle bin. Uniform cuts give half of each span's count to each end.
    Thus 32 large parents give (8,24,16). Next, 16 large give (4,12,8),
    12 middle give (6,6,0), 12 middle survive and 8 small leave the grid.
    """
    sample = _state(_MASS, [0, 0, 32])
    process = _uniform_breakup([2, 1, 2])
    process.execute(sample, 1.0, sub_steps=2)
    assert_allclose(sample.particles.population, [[10, 30, 8]], rtol=_RTOL)


def test_first_crossings_accumulate_separately_in_each_box():
    """Keep different number-to-mass ratios in the two fines ledgers.

    Particula contributors (2026), first crossings in pieces and kg per box
    https://github.com/uncscode/particula/blob/56bc9b858b56065d76dd801661acaa744dc6c691/docs/guide/processes/index.md#break-particles-into-smaller-pieces

    Synthetic small parents make two fines. For a large parent integrate
    6(1-u) in u=m/M up to 1/2 to get 9/4 fines and half of M. Each
    burst thus sends one mass unit below cutoff. The remaining 3/4 piece
    weighs one unit, requiring (1/2,1/4) at the two nodes. After 1 s
    (8,8) and (4,16) leave (4,2) and (8,4). Half of these burst again.
    """
    mass = _MASS[:2]
    sample = _state(mass, [[8, 8], [4, 16]], (0.25, 4.0))
    process = Breakup(
        mass=mass,
        breakup_rate=[1, 1],
        daughter_density=lambda m, parent: (
            2 / parent if parent == mass[0] else 6 * (1 - m / parent) / parent
        ),
    )
    process.execute(sample, 1.0)
    assert_allclose(process.fines_number, [34, 44], rtol=_RTOL)
    assert_allclose(process.fines_mass, [16e-18, 20e-18], rtol=_RTOL)
    process.execute(sample, 0.5)
    assert_allclose(process.fines_number, [40.25, 56.5], rtol=_RTOL)
    assert_allclose(process.fines_mass, [19e-18, 26e-18], rtol=_RTOL)
    # Each box retains its original 1:3 material split, including fines.
    assert_allclose(
        sample.particles.species_mass_inventory
        + np.outer(process.fines_mass, [0.25, 0.75]),
        1e-18 * np.array([[6, 18], [9, 27]]),
        rtol=_RTOL,
    )


def test_slow_exhaust_survives_rapid_exchange():
    """Follow one slow e-folding without subtracting nearly equal roots.

    Particula contributors (2026), Eq. 5.4.3.1 with source off
    https://github.com/uncscode/particula/blob/56bc9b858b56065d76dd801661acaa744dc6c691/docs/theory/dynamics/surface-reservoirs.md#theory-5.4.3-eq1

    Synthetic stiff limit. With lift 1, deposition 3(1-s) and exhaust
    4s in inverse seconds, (air,surface)=(1,3) grains has derivatives
    (-s,-3s). It stays in that ratio for 1/s seconds. Both stocks are
    observable long after the fast exchange transient would have died.
    """
    slow = 1e-9
    air, floor = _advance(
        np.array([1.0]),
        np.array([3.0]),
        np.array([3 * (1 - slow)]),
        np.array([1.0]),
        4 * slow,
        1 / slow,
    )
    assert_allclose([air, floor], np.array([[1], [3]]) / np.e, rtol=_RTOL)


def test_ventilated_tendency_near_return_balance():
    """Resolve signed deviations about balanced airborne counts.

    Particula contributors (2026), Eq. 5.4.3.1, no primary source
    https://github.com/uncscode/particula/blob/56bc9b858b56065d76dd801661acaa744dc6c691/docs/theory/dynamics/surface-reservoirs.md#theory-5.4.3-eq1

    Synthetic 3 m² floors. Deposition plus ventilation is (1,1.5)/s,
    so (12,4) and (6,12) grains aloft balance the respective returns
    (12,6) and (6,18) grains/s. A quarter-grain perturbation changes
    only removal. Divide the net by 0.25 or 4 m³ to obtain m⁻³ s⁻¹.
    """
    sample = _state(_MASS[:2], [[12.25, 3.75], [5.75, 12.25]], (0.25, 4.0))
    process = SurfaceParticleExchange(
        surface_area=3,
        initial_stock=[[8, 8], [4, 24]],
        deposition_rate=[0.5, 1],
        return_rate=[0.5, 0.25],
        ventilation_rate=0.5,
    )
    assert_allclose(
        process.rate(sample), [[-1, 1.5], [1 / 16, -3 / 32]], rtol=_RTOL
    )


def test_ventilated_air_and_deposit_follow_both_decay_modes():
    """Carry both stocks across calls with unequal geometry and exhaust.

    Particula contributors (2026), Eq. 5.4.3.1, no primary source
    https://github.com/uncscode/particula/blob/56bc9b858b56065d76dd801661acaa744dc6c691/docs/theory/dynamics/surface-reservoirs.md#theory-5.4.3-eq1

    In synthetic whole-box counts, deposition 1, lift 2 and exhaust 2
    per second give derivatives (-3x+2y,x-2y). Modes (1,1) and (2,-1)
    decay at 1 and 4 per second. Start with 8 slow plus 2 fast in box
    one, 12 slow minus 4 fast in box two. Every ln(2) seconds the
    amplitudes fall by 2 and 16. Only y is divided by area (3 m²).
    """
    sample = _state(_MASS[:1], [[12], [4]], (0.25, 4.0))
    process = SurfaceParticleExchange(
        surface_area=3,
        initial_stock=[[2], [16 / 3]],
        deposition_rate=[1],
        return_rate=[2],
        ventilation_rate=2,
    )
    for n in (1, 2):
        process.execute(sample, np.log(2.0), sub_steps=3)
        slow = np.array([[8], [12]]) / 2**n
        fast = np.array([[2], [-4]]) / 16**n
        assert_allclose(
            sample.particles.population, slow + 2 * fast, rtol=_RTOL
        )
        assert_allclose(process.surface_stock, (slow - fast) / 3, rtol=_RTOL)
