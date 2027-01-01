"""Resolved gas debits must track represented births within one native call."""

from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction
from math import ceil, fsum, inf, nextafter

import numpy as np
import pytest
from particula import Aerosol, dynamics, gas, particles
from particula.dynamics.nucleation import particle_source as source
from particula.dynamics.nucleation.species_mapping import NucleationSpeciesMap
from particula.particles.exhaustion import ExhaustionControls
from particula.util.constants import AVOGADRO_NUMBER


def _case(coefficient, capacity, volumes=(0.25,), *, minimum_precursor=1.0):
    """Map B, inert, A into A, B with one molecule of each per event."""
    boxes = len(volumes)
    names = ("B", "inert", "A")
    state = Aerosol(
        particles=particles.ParticleData(
            masses=np.zeros((boxes, capacity, 2)),
            population=np.zeros((boxes, capacity)),
            charge=np.zeros((boxes, capacity)),
            density=np.array([1000.0, 1200.0]),
            volume=np.array(volumes),
            distribution_type="particle_resolved",
        ),
        gas=gas.GasData(
            name=list(names),
            molar_mass=np.array([0.02, 0.029, 0.1]),
            concentration=np.tile([2e-14, 0.15, 1e-4], (boxes, 1)),
            partitioning=np.array([True, False, True]),
        ),
        environment=gas.EnvironmentData(
            np.full(boxes, 298.0), np.full(boxes, 1e5), np.ones((boxes, 3))
        ),
    )
    strategy = dynamics.ActivationNucleationStrategy(
        coefficient,
        dynamics.NucleationValidityDomain(
            dynamics.ClosedInterval(minimum_precursor, 1e30),
            dynamics.ClosedInterval(200.0, 400.0),
        ),
        dynamics.InjectionComposition((1, 0, 1)),
        dynamics.FormationMetadata(7e-10),
    )
    mapping = NucleationSpeciesMap(names, ((2, 0), (0, 1)))
    return state, dynamics.Nucleation(
        dynamics.NucleationSourceConfig(strategy, 2, mapping),
        dynamics.NucleationCommitConfig(
            1e20,
            0.0,
            ExhaustionControls(),
            np.ones(boxes),
            np.ones(boxes),
            np.full(boxes, 0.01),
        ),
    )


def _check_transfer(state, before):
    """Compare each debit with independently summed kg per m³ of births."""
    p = state.particles
    for box, volume in enumerate(p.volume):
        for lane, material in ((2, 0), (0, 1)):
            gain = fsum(p.population[box] * p.masses[box, :, material]) / volume
            debit = before[box, lane] - state.gas.concentration[box, lane]
            assert abs(gain - debit) <= np.spacing(before[box, lane])
    np.testing.assert_array_equal(state.gas.concentration[:, 1], before[:, 1])


_SLOT_LIMIT = 133200000000.00002


def _slot_limit_case(capacity, cap, volume=3.7, scale=1.0):
    """A limits the first birth and can leave a tiny positive balance."""
    state, process = _case(2.0, capacity, (volume,), minimum_precursor=0.0)
    state.gas.concentration[0] = [
        8.966910962738771e-15,
        1e-7,
        2.9889703209129243e-14,
    ]
    process.commit_config = replace(
        process.commit_config,
        maximum_slot_weight=cap,
        source_charge=-2.0,
        exhaustion_controls=ExhaustionControls(False, scale < 1.0),
        requested_scale=np.array([scale]),
        minimum_scale=np.array([scale]),
    )
    return state, process


@pytest.mark.parametrize(
    "cap",
    [nextafter(_SLOT_LIMIT, 0.0), _SLOT_LIMIT, nextafter(_SLOT_LIMIT, inf)],
)
@pytest.mark.parametrize("steps", [1, 2])
def test_slot_limit_at_rounded_integer(cap, steps):
    """A sixth slot preserves enough gas to attempt another substep."""
    state, process = _slot_limit_case(6, cap)
    before = state.gas.concentration.copy()
    volume = 3.7
    mass = (1 / AVOGADRO_NUMBER) * 0.1
    count = (before[0, 2] / mass) * volume
    slots = ceil(Fraction(count) / Fraction(cap))
    budget = Fraction(before[0, 2]) * Fraction(volume) / Fraction(mass)
    assert slots == ceil(budget / Fraction(cap))
    weight = count / slots
    left = Fraction(before[0, 2]) - (
        Fraction(weight) * slots * Fraction(mass) / Fraction(volume)
    )
    if steps == 2 and left > 0:
        with pytest.raises(ValueError, match="exhaustion policy"):
            process.execute(state, 2.0, sub_steps=2)
    else:
        process.execute(state, float(steps), sub_steps=steps)

    p = state.particles
    assert np.all(p.population <= cap)
    np.testing.assert_array_equal(p.population[0, :slots], weight)
    np.testing.assert_array_equal(p.charge[0, :slots], -2.0)
    np.testing.assert_array_equal(p.masses[0, :slots, 0], mass)
    np.testing.assert_array_equal(
        p.masses[0, :slots, 1], (1 / AVOGADRO_NUMBER) * 0.02
    )
    for array in (p.population, p.masses, p.charge):
        np.testing.assert_array_equal(array[0, slots:], 0.0)
    assert p.volume[0] == volume
    assert state.gas.concentration[0, 2] == max(float(left), 0.0)
    _check_transfer(state, before)


@pytest.mark.parametrize(
    "capacity, cap, volume, scale, error",
    [
        (5, _SLOT_LIMIT, 3.7, 1.0, "exhaustion policy"),
        (5, _SLOT_LIMIT, 7.4, 0.5, "requested slot count"),
        # Dividing by six rounds back to the cap, hiding the excess again.
        (6, 111000000000.00002, 3.7, 1.0, "exhaustion policy"),
    ],
)
def test_slot_limit_rejects_atomically(capacity, cap, volume, scale, error):
    """Even the final represented count exceeds the available capacity."""
    state, process = _slot_limit_case(capacity, cap, volume, scale)
    before = state.gas.concentration.copy()
    count = before[0, 2] / ((1 / AVOGADRO_NUMBER) * 0.1) * volume * scale
    assert Fraction(count) > capacity * Fraction(cap)
    with pytest.raises(ValueError, match=error):
        process.execute(state, 1.0)
    np.testing.assert_array_equal(state.gas.concentration, before)
    p = state.particles
    assert p.volume[0] == volume
    for array in (p.population, p.masses, p.charge):
        np.testing.assert_array_equal(array, 0.0)


def test_slot_limit_triggers_volume_scaling():
    """The provisional sixth slot triggers scaling before activation."""
    state, process = _slot_limit_case(5, _SLOT_LIMIT, scale=0.5)
    before = state.gas.concentration.copy()
    process.execute(state, 1.0)
    p = state.particles
    assert p.volume[0] == 1.85
    assert np.count_nonzero(p.population) == 3
    assert np.all(p.population <= _SLOT_LIMIT)
    _check_transfer(state, before)


@pytest.mark.parametrize("coefficient", [5e-17, 8e-17])
@pytest.mark.parametrize("steps", [1, 32, 128])
def test_mapped_substep_debits(coefficient, steps):
    """Both rounding directions accumulate independently by box and gas."""
    state, process = _case(coefficient, steps, (0.25, 4.0))
    state.gas.concentration[1, 2] = 1.3e-4
    before = state.gas.concentration.copy()
    process.execute(state, 128.0, sub_steps=steps)
    # Precursor depletion changes the rate by less than 2e-14 here.
    events = coefficient * 128 * before[:, 2] * AVOGADRO_NUMBER / 0.1
    np.testing.assert_allclose(
        state.particles.population.sum(axis=1),
        events * state.particles.volume,
        rtol=3e-14,
        atol=0,
    )
    _check_transfer(state, before)


def test_scarce_second_reactant_limits_births_and_both_debits():
    """B supplies two full steps, half a step and a representable remnant."""
    state, process = _case(5e-17, 4)
    state.gas.concentration[0, 0] = 2.5e-21
    before = state.gas.concentration.copy()
    process.execute(state, 4.0, sub_steps=4)
    count = 5e-17 * 1e-4 * AVOGADRO_NUMBER / 0.1 * 0.25
    # The first two ordinary debits round to float64 before subtraction.
    # The third is gas limited. Its stored count leaves some B available.
    with localcontext() as context:
        context.prec = 100
        mass = Decimal(0.02 / AVOGADRO_NUMBER)
        volume = Decimal(0.25)
        full = Decimal(float(Decimal(count) * mass / volume))
        available = Decimal(before[0, 0]) - 2 * full
        third = float(available / mass) * float(volume)
        left = available - Decimal(third) * mass / volume
        assert left > 0
        fourth = float(left / mass) * float(volume)
    np.testing.assert_array_equal(
        state.particles.population[0, 2:], [third, fourth]
    )
    np.testing.assert_allclose(
        state.particles.population[0],
        [count, count, count / 2, fourth],
        rtol=3e-15,
        atol=0,
    )
    assert state.gas.concentration[0, 0] == 0.0
    _check_transfer(state, before)


def test_failed_substep_keeps_corrected_prefix_only():
    """The last box runs out of slots after four successful substeps."""
    state, process = _case(5e-17, 5, (0.25, 4.0))
    process.commit_config = replace(
        process.commit_config,
        exhaustion_controls=ExhaustionControls(False, False),
    )
    p = state.particles
    p.population[1, 0] = 1.0
    p.masses[1, 0] = [1e-21, 0.0]
    before = state.gas.concentration.copy()
    with pytest.raises(ValueError, match="exhaustion policy"):
        process.execute(state, 5.0, sub_steps=5)
    assert np.count_nonzero(p.population[0]) == 4
    assert np.count_nonzero(p.population[1]) == 5
    np.testing.assert_array_equal(
        before[:, 2] - state.gas.concentration[:, 2], np.spacing(1e-4)
    )


def test_volume_scaling_preserves_debit_density():
    """Two slots per step fit after halving the sample on the second step."""
    state, process = _case(5e-17, 3)
    process.commit_config = replace(
        process.commit_config,
        maximum_slot_weight=5000.0,
        exhaustion_controls=ExhaustionControls(False, True),
        requested_scale=np.array([0.5]),
        minimum_scale=np.array([0.5]),
    )
    before = state.gas.concentration.copy()
    process.execute(state, 2.0, sub_steps=2)
    assert state.particles.volume[0] == 0.125
    assert before[0, 2] - state.gas.concentration[0, 2] == np.spacing(1e-4)
    _check_transfer(state, before)


def test_roundoff_ends_at_call_boundary():
    """Two independent calls each remove less than half a precursor spacing."""
    state, process = _case(2.5e-17, 4)
    before = state.gas.concentration.copy()
    for _ in range(2):
        process.execute(state, 2.0, sub_steps=2)
        assert state.gas.concentration[0, 2] == before[0, 2]
    assert np.count_nonzero(state.particles.population) == 4


@pytest.mark.parametrize("steps", [1, 16, 64, 128])
def test_subnormal_demand_limits_each_box_before_packaging(steps):
    """Even fractions of a float64 spacing must consume scarce B."""
    q = np.finfo(float).smallest_subnormal
    state, process = _case(1e-307, 128, (1e8, 0.25, 4.0, 1e-9))
    gas = state.gas.concentration
    gas[:, 0] = np.array([20, 1, 80, 20]) * q
    gas[:, 2] = 1e-16
    before = gas.copy()
    p = state.particles
    population = p.population
    assert process.execute(state, 128.0, sub_steps=steps) is state
    assert state.gas.concentration is gas
    assert p.population is population
    np.testing.assert_array_equal(gas[:, 1], before[:, 1])

    # A stays constant to float64 precision. Compute the expected event
    # density and both material budgets without rounding any product to q.
    with localcontext() as context:
        context.prec = 400
        avogadro = Decimal(AVOGADRO_NUMBER)
        mass_a = Decimal("0.1") / avogadro
        mass_b = Decimal("0.02") / avogadro
        full = Decimal("1e-307") * Decimal("1e-16") * 128 / steps / mass_a
        for box, volume in enumerate(p.volume):
            budget = Decimal(before[box, 0]) / mass_b
            events = min(budget, full * steps)
            for index, count in enumerate(population[box]):
                expected = min(full, max(0, events - index * full))
                if index >= steps:
                    expected = 0
                assert count == pytest.approx(
                    float(expected * Decimal(volume)), rel=2e-13, abs=0
                )
            for lane, material, mass in ((2, 0, mass_a), (0, 1, mass_b)):
                gain = sum(
                    Decimal(count) * Decimal(member)
                    for count, member in zip(
                        population[box], p.masses[box, :, material], strict=True
                    )
                ) / Decimal(volume)
                expected_gain = events * mass
                assert abs(gain / expected_gain - 1) < Decimal("2e-15")
                assert gas[box, lane] == float(
                    Decimal(before[box, lane]) - gain
                )


def test_subnormal_debit_publishes_only_successful_substeps():
    """A later box rejects step three after two 0.405q debits per box."""
    q = np.finfo(float).smallest_subnormal
    state, process = _case(1e-307, 3, (1e8, 4.0))
    process.commit_config = replace(
        process.commit_config,
        exhaustion_controls=ExhaustionControls(False, False),
    )
    state.gas.concentration[:, [0, 2]] = [20 * q, 1e-16]
    p = state.particles
    p.population[1, 0] = 1.0
    p.masses[1, 0] = [1e-21, 0.0]
    with pytest.raises(ValueError, match="exhaustion policy"):
        process.execute(state, 3.0, sub_steps=3)
    np.testing.assert_array_equal(
        np.count_nonzero(p.population, axis=1), [2, 3]
    )
    np.testing.assert_array_equal(p.masses[0, 2], 0)
    np.testing.assert_array_equal(state.gas.concentration[:, 0], 19 * q)


def test_subnormal_count_cannot_misrepresent_the_gas_debit():
    """One rounded count quantum in box two would overstate births by 64%."""
    q = np.finfo(float).smallest_subnormal
    state, process = _case(1e-307, 2, (1e8, 5e-26))
    state.gas.concentration[:, [0, 2]] = [20 * q, 1e-16]
    before = state.gas.concentration.copy()
    with pytest.raises(ValueError, match="represented source"):
        process.execute(state, 2.0, sub_steps=2)
    np.testing.assert_array_equal(state.gas.concentration, before)
    np.testing.assert_array_equal(state.particles.population, 0.0)
    np.testing.assert_array_equal(state.particles.masses, 0.0)


@pytest.mark.parametrize("steps", [1, 2])
def test_subnormal_event_limit_cannot_overdraw_gas(steps):
    """Rounding q / (0.6 kg/event) up to 2q events/m³ overspends B."""
    state, process = _case(1e-307, 2, (1e8,))
    state.gas.molar_mass[0] = 0.6 * AVOGADRO_NUMBER
    state.gas.concentration[0, 0] = np.finfo(float).smallest_subnormal
    before = state.gas.concentration.copy()
    with pytest.raises(ValueError, match="remaining gas"):
        process.execute(state, 2.0, sub_steps=steps)
    np.testing.assert_array_equal(state.gas.concentration, before)
    np.testing.assert_array_equal(state.particles.population, 0.0)


@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize(
    ("volume", "slots", "units", "mass", "supported"),
    [
        (0.79, 1, 180_000_000_001, 0.3, False),
        (1.0, 3, 360_000_000_004, 0.3, False),
        (1.0, 3, 360_000_000_005, 0.3, False),
        # Consecutive inventories with the same rounding directions
        # straddle the tolerance for both shortfall and overdraw.
        (1.0, 3, 400_014_803_515, 0.3, False),
        (1.0, 3, 400_014_803_524, 0.3, True),
        (1.0, 3, 399_985_197_566, 0.3, False),
        (1.0, 3, 399_985_197_575, 0.3, True),
        (1.0, 3, 10**12, 1.0, True),
        # Adjacent volumes produce subnormal counts from a normal density.
        (2.7754055165224394e-5, 1, 5_404_319_552_844_605, 0.3, False),
        (2.7754055165224398e-5, 1, 5_404_319_552_844_605, 0.3, True),
    ],
)
def test_combined_subnormal_rounding(
    volume, slots, units, mass, supported, steps
):
    """Admission and slot rounding can each pass but miss the joint target."""
    q = np.finfo(float).smallest_subnormal
    state, process = _case(1e-307, 6, (volume,))
    process.source_config = replace(process.source_config, precursor_index=1)
    state.gas.molar_mass[0] = mass * AVOGADRO_NUMBER
    if mass == 1.0:
        # The source converts one molecule to moles before multiplication.
        state.gas.molar_mass[0] = np.nextafter(AVOGADRO_NUMBER, np.inf)
    assert (1 / AVOGADRO_NUMBER) * state.gas.molar_mass[0] == mass
    state.gas.concentration[0] = [units * q, 0.15, 1e-16]
    before = state.gas.concentration.copy()
    with localcontext() as context:
        context.prec = 1100
        budget = Decimal(before[0, 0])
        target = budget / Decimal(mass)
        admitted = Decimal(float(target))
        weight = float(admitted) * volume / slots
        realized = Decimal(weight) * slots / Decimal(volume)
        assert abs(admitted - target) <= target / 10**12
        assert abs(realized - admitted) <= admitted / 10**12
        error = abs(realized * Decimal(mass) - budget)
        assert (error <= budget / 10**12) == supported
        if mass == 1.0:
            assert error == budget / 10**12
    process.commit_config = replace(
        process.commit_config,
        maximum_slot_weight=float(target) / 2.5 if slots == 3 else 1.0,
        exhaustion_controls=ExhaustionControls(False, False),
    )
    p = state.particles
    if not supported:
        with pytest.raises(ValueError, match="remaining gas"):
            process.execute(state, float(steps), sub_steps=steps)
        np.testing.assert_array_equal(state.gas.concentration, before)
        np.testing.assert_array_equal(p.population, 0.0)
        np.testing.assert_array_equal(p.masses, 0.0)
        return
    process.execute(state, float(steps), sub_steps=steps)
    np.testing.assert_array_equal(p.population[0, :slots], weight)
    # Exactly at tolerance, a full q remains available for step two.
    assert p.population[0, slots] == (q if mass == 1.0 and steps == 2 else 0.0)
    assert state.gas.concentration[0, 0] == (
        q if mass == 1.0 and steps == 1 else 0.0
    )
    np.testing.assert_array_equal(state.gas.concentration[0, 1:], before[0, 1:])


@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize("volume", [1.25, 1.5, 1.75, 2.5])
def test_subnormal_count_round_trip_cannot_hide_volume_error(volume, steps):
    """A rounded count divided by volume can round back to q events/m³."""
    q = np.finfo(float).smallest_subnormal
    state, process = _case(1e-307, 2, (volume,))
    state.gas.molar_mass[0] = 100.0 * AVOGADRO_NUMBER
    state.gas.concentration[0, [0, 2]] = [100 * q, 1e-16]
    before = state.gas.concentration.copy()
    with pytest.raises(ValueError, match="represented source count"):
        process.execute(state, 2.0, sub_steps=steps)
    np.testing.assert_array_equal(state.gas.concentration, before)
    np.testing.assert_array_equal(state.particles.volume, [volume])
    np.testing.assert_array_equal(state.particles.population, 0)
    np.testing.assert_array_equal(state.particles.masses, 0)


@pytest.mark.parametrize("steps", [1, 2])
def test_subnormal_density_accepts_exact_slot_counts(steps):
    """One density quantum can map to subnormal or normal slot counts."""
    q = np.finfo(float).smallest_subnormal
    volumes = (1.0, 2.0, 3.0, 2.0**54)
    state, process = _case(1e-307, 2, volumes)
    state.gas.molar_mass[0] = 100.0 * AVOGADRO_NUMBER
    state.gas.concentration[:, [0, 2]] = [100 * q, 1e-16]
    process.execute(state, 2.0, sub_steps=steps)
    np.testing.assert_array_equal(
        state.particles.population[:, 0], q * np.array(volumes)
    )
    np.testing.assert_array_equal(state.particles.population[:, 1], 0)
    np.testing.assert_array_equal(state.particles.masses[:, 0, 1], 100.0)
    np.testing.assert_array_equal(state.gas.concentration[:, 0], 0)


def test_subnormal_slot_split_preserves_only_representable_prefix():
    """A second box cannot split three count quanta across two slots."""
    q = np.finfo(float).smallest_subnormal
    state, process = _case(q, 6, (2.0, 3.0))
    process.commit_config = replace(
        process.commit_config, maximum_slot_weight=2 * q
    )
    state.gas.molar_mass[0] = 100.0 * AVOGADRO_NUMBER
    state.gas.concentration[:, [0, 2]] = [300 * q, 0.2 / AVOGADRO_NUMBER]
    # Both boxes admit 2q events/m³ first. The remaining 1q events/m³
    # would give the second box two slots of 1.5q each, rounded to 2q.
    with pytest.raises(ValueError, match="represented source count"):
        process.execute(state, 2.0, sub_steps=2)
    np.testing.assert_array_equal(
        state.particles.population,
        np.array([[2, 2, 0, 0, 0, 0], [2, 2, 2, 0, 0, 0]]) * q,
    )
    np.testing.assert_array_equal(state.gas.concentration[:, 0], 100 * q)


@pytest.mark.parametrize("inventory", [99, 100, 101, 120, 140, 149, 150, 160])
@pytest.mark.parametrize("volume", [1e8, 2.0**54])
def test_subnormal_potential_preserves_affordable_remainder(inventory, volume):
    """A rounded q event limit need not mean that q exhausts the gas."""
    q = np.finfo(float).smallest_subnormal
    state, process = _case(1.7e-9, 2, (volume,))
    state.gas.molar_mass[0] = 100.0 * AVOGADRO_NUMBER
    state.gas.concentration[0, [0, 2]] = [inventory * q, 1e-16]
    process.execute(state, q)
    # The rounded potential is q events/m³. At 99q even that smallest
    # event density is unaffordable, so the entire inventory stays in gas.
    paid = 100 if inventory >= 100 else 0
    assert state.gas.concentration[0, 0] == (inventory - paid) * q
    assert state.particles.population[0, 0] == (q * volume if paid else 0)
    assert state.particles.masses[0, 0, 1] == paid
    assert state.particles.population[0, 1] == 0


@pytest.mark.parametrize("volume", [1e8, 2.0**54])
@pytest.mark.parametrize("mass", [100.0, 2.0**60])
def test_subnormal_true_limit_cannot_discard_gas(volume, mass):
    """The 1.25q limit must hold even with normal counts and debits."""
    q = np.finfo(float).smallest_subnormal
    state, process = _case(1e-307, 2, (volume,))
    state.gas.molar_mass[0] = mass * AVOGADRO_NUMBER
    state.gas.concentration[0, [0, 2]] = [1.25 * mass * q, 1e-16]
    before = state.gas.concentration.copy()
    with pytest.raises(ValueError, match="remaining gas"):
        process.execute(state, 2.0)
    np.testing.assert_array_equal(state.gas.concentration, before)
    np.testing.assert_array_equal(state.particles.population, 0)


def _subnormal_scaling(precursors):
    """Fill two slots, then halve the volume to fit the next births."""
    q = np.finfo(float).smallest_subnormal
    boxes = len(precursors)
    state, process = _case(float(q), 3, (1.0,) * boxes)
    process.commit_config = replace(
        process.commit_config,
        maximum_slot_weight=float(3 * q),
        exhaustion_controls=ExhaustionControls(False, True),
        requested_scale=np.full(boxes, 0.5),
        minimum_scale=np.full(boxes, 0.5),
    )
    state.gas.molar_mass[0] = 100.0 * AVOGADRO_NUMBER
    state.gas.concentration[:, 0] = 1000 * q
    state.gas.concentration[:, 2] = np.array(precursors) / AVOGADRO_NUMBER
    return state, process


def test_scaling_must_preserve_preexisting_subnormal_counts():
    """Rounding 1.5q up to 2q in box two must roll back both boxes."""
    q = np.finfo(float).smallest_subnormal
    state, process = _subnormal_scaling([0.4, 0.6])
    before = state.gas.concentration.copy()
    with pytest.raises(ValueError, match="scaled.*count"):
        process.execute(state, 2.0, sub_steps=2)
    # The first substep remains intact, including the original sample size.
    p = state.particles
    np.testing.assert_array_equal(p.volume, 1.0)
    np.testing.assert_array_equal(
        p.population, np.array([[2, 2, 0], [3, 3, 0]]) * q
    )
    np.testing.assert_array_equal(p.masses[:, 2], 0.0)
    np.testing.assert_array_equal(p.masses[:, :2, 1], 100.0)
    before[:, 0] = np.array([600, 400]) * q
    np.testing.assert_array_equal(state.gas.concentration, before)


def test_scaling_accepts_exact_subnormal_counts():
    """Halving two 2q counts leaves the original density unchanged."""
    q = np.finfo(float).smallest_subnormal
    state, process = _subnormal_scaling([0.4])
    process.execute(state, 2.0, sub_steps=2)
    p = state.particles
    np.testing.assert_array_equal(p.volume, 0.5)
    np.testing.assert_array_equal(p.population, np.array([[1, 1, 2]]) * q)
    np.testing.assert_array_equal(p.masses[0, :, 1], 100.0)
    assert state.gas.concentration[0, 0] == 200 * q


@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize(
    ("density", "volume", "scale"),
    [
        (1e-250, 2.569141358381888e-62, 0.5),
        # Only A's debit has subnormal spacing, but B limits the transfer.
        (1e-270, 2.569141358381888e-42, 0.5),
        (1e-250, 8.893181625149552e-62, 1.0),
    ],
)
def test_subnormal_weights_bill_both_gases(density, volume, scale, steps):
    """Three rounded slots can differ from the count before splitting."""
    state, process = _case(density * 1e-20, 4, (volume,))
    process.source_config = replace(process.source_config, precursor_index=1)
    gas_data = state.gas
    if density == 1e-270:
        gas_data.molar_mass[0] = np.nextafter(AVOGADRO_NUMBER, np.inf)
    mass = gas_data.molar_mass * (1 / AVOGADRO_NUMBER)
    gas_data.concentration[0, 0] = density * mass[0]
    gas_data.concentration[0, 2] = 2 * density * mass[2]
    before = gas_data.concentration.copy()
    process.commit_config = replace(
        process.commit_config,
        maximum_slot_weight=density * volume * scale / 2.5,
        exhaustion_controls=ExhaustionControls(False, scale < 1),
        minimum_volume=np.array([volume / 4]),
        requested_scale=np.array([scale]),
        minimum_scale=np.array([scale]),
    )
    if scale == 1 and steps == 2:
        # The positive remainder cannot fill a second step accurately.
        with pytest.raises(ValueError, match="count lost precision"):
            process.execute(state, 2.0, sub_steps=2)
    else:
        process.execute(state, float(steps), sub_steps=steps)
    p = state.particles
    assert p.volume[0] == volume * scale
    assert np.count_nonzero(p.population) == 3
    assert 0 < p.population[0, 0] < np.finfo(float).tiny
    assert gas_data.concentration[0, 1] == before[0, 1]
    with localcontext() as context:
        context.prec = 400
        for lane, material in ((0, 1), (2, 0)):
            gain = _birth_mass(state, material)
            budget = Decimal(before[0, lane])
            assert gain - budget <= budget / 10**12
            assert gas_data.concentration[0, lane] == max(
                0, float(budget - gain)
            )
    assert (gas_data.concentration[0, 0] > 0) == (scale == 1)


@pytest.mark.parametrize(
    ("scale", "supported"),
    [(5.9999999998848e-5, True), (3.9999999998848e-5, False)],
)
def test_subnormal_scaled_volume_bills_normal_weights(scale, supported):
    """Rounding the final volume alone changes both represented debits."""
    volume = 10**16 * np.finfo(float).smallest_subnormal
    coefficient = 1e35 / (0.15 / 0.029 * AVOGADRO_NUMBER)
    state, process = _case(coefficient, 4, (volume,))
    process.source_config = replace(process.source_config, precursor_index=1)
    mass = state.gas.molar_mass * (1 / AVOGADRO_NUMBER)
    state.gas.concentration[0, [0, 2]] = 2e35 * mass[[0, 2]]
    before = state.gas.concentration.copy()
    process.commit_config = replace(
        process.commit_config,
        maximum_slot_weight=2e35 * volume * scale,
        exhaustion_controls=ExhaustionControls(False, True),
        minimum_volume=np.array([volume * scale / 2]),
        requested_scale=np.array([scale]),
        minimum_scale=np.array([scale]),
    )
    p = state.particles
    if not supported:
        with pytest.raises(ValueError, match="count lost precision"):
            process.execute(state, 1.0)
        np.testing.assert_array_equal(p.volume, volume)
        np.testing.assert_array_equal(p.population, 0.0)
        np.testing.assert_array_equal(p.masses, 0.0)
        np.testing.assert_array_equal(state.gas.concentration, before)
        return
    process.execute(state, 1.0)
    assert 0 < p.volume[0] < np.finfo(float).tiny < p.population[0, 0]
    assert np.count_nonzero(p.population) == 1
    with localcontext() as context:
        context.prec = 400
        for lane, material in ((0, 1), (2, 0)):
            assert state.gas.concentration[0, lane] == float(
                Decimal(before[0, lane]) - _birth_mass(state, material)
            )
    assert state.gas.concentration[0, 1] == before[0, 1]


def _tiny_volume_source(capacity):
    """Scale a normal count into a volume where count times mass loses bits."""
    volume = 4.940656458412465e-308
    scale = 4.438987246681563e-5
    potential = 1.6011055696722776e25
    state, process = _case(5.140150141613545, capacity, (volume,))
    process.source_config = replace(process.source_config, precursor_index=1)
    state.gas.concentration[0, [0, 2]] = [
        1.0634793396441817,
        5.317396698220908,
    ]
    assert process.rate(state)[0] == potential
    process.commit_config = replace(
        process.commit_config,
        maximum_slot_weight=2 * potential * volume * scale,
        exhaustion_controls=ExhaustionControls(False, True),
        minimum_volume=np.array([volume * scale / 2]),
        requested_scale=np.array([scale]),
        minimum_scale=np.array([scale]),
    )
    return state, process


@pytest.mark.parametrize("direct", [False, True])
def test_conservation_avoids_rounding_extensive_mass(direct):
    """Stored births conserve density despite subnormal extensive mass."""
    state, process = _tiny_volume_source(1)
    before = state.gas.concentration.copy()
    if direct:
        records = source.finalize_particle_source(
            source.PotentialEventData(process.rate(state), 1.0),
            process.source_config.strategy.injection_composition,
            state.gas,
        )
        config = source.ParticleSourceCommitConfig(
            **vars(process.commit_config),
            species_map=process.source_config.species_map,
        )
        result = source.commit_particle_source(
            *records, state.particles, state.gas, config
        )
    else:
        process.execute(state, 1.0)
    p = state.particles
    assert p.population[0, 0] == 3.511466442804344e-287
    assert 0 < p.volume[0] < np.finfo(float).tiny
    with localcontext() as context:
        context.prec = 400
        for lane, material in ((0, 1), (2, 0)):
            gain = _birth_mass(state, material)
            assert state.gas.concentration[0, lane] == float(
                Decimal(before[0, lane]) - gain
            )
            if direct:
                assert result.gas_mass_removed[0, lane] == float(gain)
                assert abs(result.conservation_residual[0, material]) <= (
                    np.spacing(before[0, lane])
                )
    assert state.gas.concentration[0, 1] == before[0, 1]


@pytest.mark.parametrize("corrupt", [False, True])
def test_tiny_volume_still_checks_existing_particles(monkeypatch, corrupt):
    """An existing slot can have finite mass density but overflow count/V."""
    state, process = _tiny_volume_source(2)
    p = state.particles
    p.population[0, 0] = 1e10
    p.masses[0, 0, 0] = 1e-30
    if not corrupt:
        process.execute(state, 1.0)
        assert p.population[0, 1] > 0
        assert p.masses[0, 0, 0] == 1e-30
        return
    original = source.activate_slots

    def change_existing_mass(staged, *args):
        counts = original(staged, *args)
        staged.masses[0, 0, 0] *= 1.01
        return counts

    monkeypatch.setattr(source, "activate_slots", change_existing_mass)
    before = p.copy()
    gas_before = state.gas.concentration.copy()
    with pytest.raises(ValueError, match="must conserve mass"):
        process.execute(state, 1.0)
    np.testing.assert_array_equal(p.volume, before.volume)
    np.testing.assert_array_equal(p.population, before.population)
    np.testing.assert_array_equal(p.masses, before.masses)
    np.testing.assert_array_equal(state.gas.concentration, gas_before)


def _birth_mass(state, material=1):
    """Compute realized kg/m³ of a material from stored counts."""
    p = state.particles
    return sum(
        Decimal(weight) * Decimal(mass)
        for weight, mass in zip(
            p.population[0], p.masses[0, :, material], strict=True
        )
    ) / Decimal(p.volume[0])


@pytest.mark.parametrize("steps", [1, 3])
@pytest.mark.parametrize("slots", [1, 5])
@pytest.mark.parametrize(
    ("volume", "duration"),
    [
        (0.35, 1.2351641146031167),
        (0.13, 3.70549234380935),
        (1.0, 1.2351641146031167),
    ],
)
def test_subnormal_debit_rounds_after_count_and_volume(
    volume, duration, slots, steps
):
    """The realized density selects the correct side of a half-q midpoint."""
    q = np.finfo(float).smallest_subnormal
    state, process = _case(1e-307, slots * steps, (volume,))
    state.gas.concentration[0, [0, 2]] = [20 * q, 1e-16]
    count = process.rate(state)[0] * volume * duration
    process.commit_config = replace(
        process.commit_config, maximum_slot_weight=float(count / (slots - 0.1))
    )
    process.execute(state, duration * steps, sub_steps=steps)
    p = state.particles
    assert np.count_nonzero(p.population) == slots * steps
    with localcontext() as context:
        context.prec = 400
        gain = _birth_mass(state)
        assert state.gas.concentration[0, 0] == float(Decimal(20 * q) - gain)


def _cutoff_case(capacity, exponent=None):
    """Split a near-depleting debit across three slots."""
    q = np.finfo(float).smallest_subnormal
    if exponent is None:
        volume, duration = 0.13, 0.0011125369292536006
        inventory = np.finfo(float).tiny + 2 * q
    else:
        volume = 0.35
        duration = np.ldexp(0.0022250738585072017, exponent)
        inventory = np.ldexp(2 * np.finfo(float).tiny + 6 * q, exponent)
    state, process = _case(1e-288, capacity, (volume,))
    state.gas.concentration[0, [0, 2]] = [inventory, 1e-16]
    count = process.rate(state)[0] * duration * volume
    process.commit_config = replace(
        process.commit_config,
        maximum_slot_weight=float(count / 2.9),
        exhaustion_controls=ExhaustionControls(False, False),
    )
    return state, process, duration


@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize("exponent", [None, -1, 0, 1, 7, 24, 48])
def test_normal_cutoff_bills_realized_slots_across_substeps(steps, exponent):
    """Normal debits can leave subnormal gas after cancellation."""
    state, process, duration = _cutoff_case(4, exponent)
    before = state.gas.concentration.copy()
    process.execute(state, duration * steps, sub_steps=steps)
    assert np.count_nonzero(state.particles.population) == steps + 2
    np.testing.assert_array_equal(state.gas.concentration[:, 1:], before[:, 1:])
    with localcontext() as context:
        context.prec = 400
        remaining = Decimal(before[0, 0]) - _birth_mass(state)
        q = Decimal(np.finfo(float).smallest_subnormal)
        if steps == 2:
            # The last slot must spend the unrounded balance.
            assert abs(remaining / q) < min(
                Decimal("0.5"), Decimal("1e-12") * Decimal(2) ** (exponent or 0)
            )
        assert state.gas.concentration[0, 0] == float(remaining)


@pytest.mark.parametrize(("exponent", "left"), [(None, 3), (0, 7)])
def test_normal_cutoff_rollback_keeps_billed_prefix(exponent, left):
    """No fourth slot exists, so the first step's balance must survive."""
    state, process, duration = _cutoff_case(3, exponent)
    with pytest.raises(ValueError, match="exhaustion policy"):
        process.execute(state, 2 * duration, sub_steps=2)
    assert np.count_nonzero(state.particles.population) == 3
    assert (
        state.gas.concentration[0, 0]
        == left * np.finfo(float).smallest_subnormal
    )


def _commit_slots(state, process, duration, slots):
    """Run a single native transaction and return its diagnostics."""
    volume = state.particles.volume[0]
    rate = process.rate(state)
    records = source.finalize_particle_source(
        source.PotentialEventData(rate, duration),
        process.source_config.strategy.injection_composition,
        state.gas,
    )
    config = source.ParticleSourceCommitConfig(
        float(records[1].gas_admitted_event_count[0] * volume / (slots - 0.1)),
        0.0,
        ExhaustionControls(False, False),
        np.ones(1),
        np.ones(1),
        np.array([0.01]),
        species_map=process.source_config.species_map,
    )
    return source.commit_particle_source(
        *records, state.particles, state.gas, config
    )


@pytest.mark.parametrize(
    ("volume", "duration", "coefficient", "slots"),
    [
        (0.35, 1.2351641146031167, 1e-307, 1),
        (0.13, 3.70549234380935, 1e-307, 1),
        (0.13, 0.0011125369292536006, 1e-288, 3),
        (0.29, 0.001112536929253601, 1e-288, 3),
        (0.35, 0.0022250738585072017, 1e-288, 3),
        # The approximate debit has normal spacing. The realized debit
        # is just below it and still has subnormal spacing.
        (0.35, np.ldexp(0.0022250738585072017, 51), 1e-288, 3),
    ],
)
def test_commit_reports_realized_debit(volume, duration, coefficient, slots):
    """Concrete diagnostics round the transfer independently of the gas."""
    state, process = _case(coefficient, slots, (volume,))
    # At ordinary inventories the rounded concentration cannot expose
    # these debits. The transaction must still report the transfer.
    initial = 1e-16
    state.gas.concentration[0, [0, 2]] = [initial, 1e-16]
    result = _commit_slots(state, process, duration, slots)
    assert result.activated_slot_count[0] == slots
    assert not result.gas_mass_removed.flags.writeable
    assert result.gas_mass_removed[0, 1] == 0
    with localcontext() as context:
        context.prec = 400
        transfer = _birth_mass(state)
        assert result.gas_mass_removed[0, 0] == float(transfer)
        assert state.gas.concentration[0, 0] == float(
            Decimal(initial) - transfer
        )


@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize(
    ("volume", "exponent"), [(0.13, 0), (0.25, 0), (0.29, 0), (0.29, 52)]
)
def test_gas_limit_preserves_representable_remainder(volume, exponent, steps):
    """At 0.29 m³ even a debit with normal spacing leaves usable gas."""
    q = np.finfo(float).smallest_subnormal
    inventory = np.ldexp(np.finfo(float).tiny + q, exponent)
    state, process = _case(np.ldexp(1e-288, exponent), 4, (volume,))
    state.gas.concentration[0, [0, 2]] = [inventory, 1e-16]
    count = inventory / (0.02 / AVOGADRO_NUMBER) * volume
    process.commit_config = replace(
        process.commit_config, maximum_slot_weight=float(count / 2.9)
    )
    process.execute(state, 0.01 * steps, sub_steps=steps)
    p = state.particles
    assert np.count_nonzero(p.population) == 3 + (volume == 0.29 and steps == 2)
    with localcontext() as context:
        context.prec = 400
        left = Decimal(inventory) - _birth_mass(state)
        assert state.gas.concentration[0, 0] == float(left)
        if steps == 2 and volume == 0.29:
            assert abs(left / Decimal(q)) < min(
                Decimal("0.5"), Decimal("1e-12") * 2**exponent
            )


@pytest.mark.parametrize("steps", [1, 2, 3])
@pytest.mark.parametrize("volume", [1.0, 0.13])
@pytest.mark.parametrize("inventory", [11, 12])
def test_half_spacing_balance_limits_events_once(inventory, volume, steps):
    """A debit near 6.5q leaves a balance that can round either way."""
    q = np.finfo(float).smallest_subnormal
    state, process = _case(1.6057133489840516e-306, 3, (volume,))
    state.gas.concentration[0] = [inventory * q, 0.15, 1e-16]
    process.execute(state, float(steps), sub_steps=steps)
    p = state.particles
    assert np.count_nonzero(p.population) == min(steps, 2)
    np.testing.assert_array_equal(state.gas.concentration[0, 1:], [0.15, 1e-16])
    with localcontext() as context:
        context.prec = 400
        initial = Decimal(inventory * q)
        mass = Decimal(p.masses[0, 0, 1])
        first = Decimal(p.population[0, 0]) * mass / Decimal(volume)
        left = initial - first
        assert float(left) == (inventory - (7 if volume == 1.0 else 6)) * q
        if steps > 1:
            # At V=1 the rounded second debit exceeds the published gas.
            # Admission must use the remaining inventory before rounding.
            assert p.population[0, 1] == float(left / mass) * volume
            assert abs((initial - _birth_mass(state)) / Decimal(q)) < Decimal(
                "1e-12"
            )
        assert state.gas.concentration[0, 0] == float(
            initial - _birth_mass(state)
        )


def test_unrepresentable_carried_limit_rejects_before_second_birth():
    """After spending 0.6q, the remaining 0.4q cannot pay for another q events."""
    q = np.finfo(float).smallest_subnormal
    state, process = _case(1e-307, 2, (1.0,))
    state.gas.molar_mass[0] = 0.6 * AVOGADRO_NUMBER
    state.gas.concentration[0] = [q, 0.15, 1e-16]
    duration = q / process.rate(state)[0]
    with pytest.raises(ValueError, match="source demand exceeds remaining gas"):
        process.execute(state, 2 * duration, sub_steps=2)
    np.testing.assert_array_equal(state.particles.population[0], [q, 0.0])
    np.testing.assert_array_equal(state.particles.masses[0, 1], 0.0)
    np.testing.assert_array_equal(
        state.gas.concentration[0], [0.0, 0.15, 1e-16]
    )


@pytest.mark.parametrize("exponent", [-1, 0, 1, 900])
@pytest.mark.parametrize(("capacity", "steps"), [(3, 1), (3, 2), (4, 2)])
def test_exact_exhaustion_leaves_no_gas_for_a_fourth_slot(
    exponent, capacity, steps
):
    """Three equal counts at 3 m³ consume B exactly across scales."""
    state, process = _case(np.ldexp(1e-275, exponent), capacity, (3.0,))
    inventory = np.ldexp(1.5031262700067303e-292, exponent)
    state.gas.concentration[0] = [inventory, 0.15, 1e-16]
    state.gas.molar_mass[0] = np.nextafter(
        np.ldexp(1.0, -84) * AVOGADRO_NUMBER, np.inf
    )
    duration = 0.4827965948646254
    if steps == 1:
        result = _commit_slots(state, process, duration, 3)
        assert result.gas_mass_removed[0, 0] == inventory
    else:
        process.commit_config = replace(
            process.commit_config,
            maximum_slot_weight=np.ldexp(3.007726606265655e-267, exponent),
            exhaustion_controls=ExhaustionControls(False, False),
        )
        process.execute(state, steps * duration, sub_steps=steps)
    assert np.count_nonzero(state.particles.population) == 3
    with localcontext() as context:
        context.prec = 1100
        assert _birth_mass(state) == Decimal(inventory)
    np.testing.assert_array_equal(state.gas.concentration[0, :2], [0.0, 0.15])


@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize(
    ("volume", "inventory", "coefficient", "duration", "slots", "positive"),
    [
        (0.13, 2.3e-21, 0.1, 0.01, 3, True),
        (0.25, 5.7000000000000004e-21, 0.1, 0.01, 5, False),
        (0.29, 4.9e-21, 0.1, 0.01, 5, False),
        # The same affordable demand rounds in opposite directions when
        # split into four or five slots, or converted at another volume.
        (0.25, 2.0000000000000002e-21, 0.1, 0.001, 4, True),
        (0.25, 2.0000000000000002e-21, 0.1, 0.001, 5, False),
        (0.35, 2.0000000000000002e-21, 0.1, 0.001, 4, False),
        (0.35, 2.0000000000000002e-21, 0.1, 0.001, 5, True),
        (0.29, 1.8807909613156604e-37, np.ldexp(1e-288, 900), 0.01, 3, True),
        (
            0.35,
            np.ldexp(
                2 * np.finfo(float).tiny
                + 6 * np.finfo(float).smallest_subnormal,
                900,
            ),
            np.ldexp(1e-288, 900),
            0.0022250738585072017,
            3,
            True,
        ),
    ],
)
def test_normal_cancellation_bills_slots(
    volume, inventory, coefficient, duration, slots, positive, steps
):
    """Near exhaustion the stored counts determine the sign of the balance."""
    state, process = _case(coefficient, slots + int(positive), (volume,))
    state.gas.concentration[0] = [inventory, 0.15, 1e-16]
    potential = process.rate(state)[0] * duration
    if steps == 1:
        result = _commit_slots(state, process, duration, slots)
    else:
        count = min(potential, inventory / (0.02 / AVOGADRO_NUMBER)) * volume
        process.commit_config = replace(
            process.commit_config,
            maximum_slot_weight=float(count / (slots - 0.1)),
            exhaustion_controls=ExhaustionControls(False, False),
        )
        process.execute(state, steps * duration, sub_steps=steps)
    p = state.particles
    with localcontext() as context:
        context.prec = 400
        mass = Decimal(p.masses[0, 0, 1])
        if Decimal(potential) * mass <= Decimal(inventory):
            np.testing.assert_array_equal(
                p.population[0, :slots], potential * volume / slots
            )
        first = (
            sum(Decimal(w) for w in p.population[0, :slots])
            * mass
            / Decimal(volume)
        )
        left = Decimal(inventory) - first
        assert (left > 0) == positive
        assert abs(left) < Decimal(inventory) / 10**12
        if steps == 1:
            assert result.gas_mass_removed[0, 0] == float(first)
        elif positive:
            assert p.population[0, slots] == float(left / mass) * volume
        remaining = Decimal(inventory) - _birth_mass(state)
        assert state.gas.concentration[0, 0] == max(0.0, float(remaining))
    assert np.count_nonzero(p.population) == slots + (positive and steps == 2)
    assert state.gas.concentration[0, 1] == 0.15


def _joint_limit_case(volume, small, large, molar_mass, reverse, capacity):
    """Drive births from the inert lane so both reactants can be scarce."""
    state, process = _case(1e-307, capacity, (volume,))
    process.source_config = replace(process.source_config, precursor_index=1)
    process.commit_config = replace(
        process.commit_config,
        exhaustion_controls=ExhaustionControls(False, False),
    )
    lanes = [2, 0] if reverse else [0, 2]
    state.gas.concentration[0, lanes] = [small, large]
    state.gas.molar_mass[lanes] = [0.02, molar_mass]
    return state, process, lanes


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize("case", ["scarce", "funded", "tie", "rounded_tie"])
def test_joint_limit_keeps_nonlimiting_balance(case, steps, reverse):
    """Only an exact limiter can discard a positive balance rounded to zero."""
    q = np.finfo(float).smallest_subnormal
    if case in ("tie", "rounded_tie"):
        # A power-of-two ratio gives equal capacities. Moving the larger
        # inventory down one ULP breaks the tie only in exact arithmetic.
        volume = 1.5
        small = 1_000_000_000_040 * q
        large = small * 2**16
        molar_mass = 0.02 * 2**16
        if case == "rounded_tie":
            large = np.nextafter(large, 0.0)
    else:
        small, molar_mass = 1e12 * q, 2000.0
        if case == "funded":
            volume, large = 0.13, 4.9406564584112354e-307
        else:
            volume, large = 1.5, 4.940656458411231e-307
    state, process, lanes = _joint_limit_case(
        volume, small, large, molar_mass, reverse, 2
    )
    potential = process.rate(state)[0]
    process.execute(state, float(steps), sub_steps=steps)
    weights = state.particles.population[0]
    with localcontext() as context:
        context.prec = 400
        masses = [Decimal(m / AVOGADRO_NUMBER) for m in (0.02, molar_mass)]
        limits = [Decimal(small) / masses[0], Decimal(large) / masses[1]]
        assert limits[1] <= limits[0] < Decimal(potential)
        assert (limits[0] == limits[1]) == (case == "tie")
        if case == "rounded_tie":
            assert float(limits[0]) == float(limits[1])
        assert weights[0] == float(min(limits)) * volume
        left = [
            limit - Decimal(weights[0]) / Decimal(volume) for limit in limits
        ]
        assert 0 < left[0] * masses[0] < Decimal(q) / 2
        assert left[1] * masses[1] > Decimal(q) / 2
        expected = (
            float(min(left)) * volume if steps == 2 and case != "tie" else 0.0
        )
        assert weights[1] == expected
        for lane, events, mass in zip(lanes, left, masses, strict=True):
            remaining = (events - Decimal(expected) / Decimal(volume)) * mass
            if case == "funded":
                assert remaining > 0
            assert state.gas.concentration[0, lane] == max(
                0.0, float(remaining)
            )
    assert state.gas.concentration[0, 1] == 0.15


def test_joint_limit_rollback_keeps_only_first_birth():
    """The carried co-reactant funds a second birth but no slot is free."""
    q = np.finfo(float).smallest_subnormal
    state, process, _ = _joint_limit_case(
        0.13, 1e12 * q, 4.9406564584112354e-307, 2000.0, False, 1
    )
    with pytest.raises(ValueError, match="exhaustion policy"):
        process.execute(state, 2.0, sub_steps=2)
    assert state.particles.population[0, 0] > 0
    np.testing.assert_array_equal(state.gas.concentration[0], [0.0, 0.15, q])
