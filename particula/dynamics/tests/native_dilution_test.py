"""Native all-gas dilution, raw storage and transaction regressions."""

from copy import deepcopy
from decimal import ROUND_DOWN, Decimal, DefaultContext, Inexact, localcontext

import numpy as np
import pytest
from particula import Aerosol, FunctionProcess, _cpu_batch
from particula.dynamics import Dilution, DilutionStrategy
from particula.dynamics import dilution as module
from particula.dynamics.tests.dilution_test import _make_aerosol
from particula.dynamics.tests.native_runnable_test import state
from particula.extension_fields import FieldSpec
from particula.particles.slot_management import activate_slots


def snapshots(aerosol):
    """Capture all physical arrays and their identities independently."""
    return [
        (array, array.copy())
        for container in (aerosol.particles, aerosol.gas, aerosol.environment)
        for array in vars(container).values()
        if isinstance(array, np.ndarray)
    ] + [
        (array, array.copy())
        for _, array in (
            *aerosol.fields.items(),
            *aerosol.fields.transaction_arrays(),
        )
    ]


def tracer_state(volume=0.25):
    """Give unequal counts scalar and species-resolved tracer inventories."""
    aerosol = state(volume)
    aerosol.particles.population[:] = [[4.0, 8.0]]
    for name, axes, values in (
        ("lab.scalar", ("box", "particle"), [[3.0, 4.0]]),
        (
            "lab.vector",
            ("box", "particle", "particle_species"),
            [[[1.0, 5.0], [2.0, 1.0]]],
        ),
    ):
        aerosol.fields.add(
            FieldSpec(name, axes, "fg", particle_policy="additive"),
            np.array(values),
        )
    return aerosol


def _survivors(initial, duration, rate=1.0):
    """Round only after scaling the analytic decay at high precision."""
    with localcontext() as context:
        context.prec = 120
        depth = Decimal(rate) * Decimal(duration)
        return float(Decimal(initial) * (-depth).exp())


@pytest.mark.parametrize("depth", [700, 745, 746, 750, 786, 787, 800])
def test_deep_dilution_scalar(depth):
    """Distinguish factor underflow from final count underflow."""
    result = module.get_dilution_step(0.25, 1e18, 4.0 * depth)
    assert isinstance(result, float)
    np.testing.assert_allclose(
        result, _survivors(1e18, depth), rtol=1e-15, atol=0
    )


def test_deep_dilution_broadcast():
    """Mix ordinary and deep losses up to the largest finite input."""
    initial = np.array([0.0, 1e18, np.finfo(float).max])
    depths = [1, 745, 746, 1454, 1455]
    expected = [
        [_survivors(value, depth) for value in initial] for depth in depths
    ]
    result = module.get_dilution_step(
        0.25, initial, 4.0 * np.array(depths)[:, None]
    )
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result[0], initial * np.exp(-1.0))
    np.testing.assert_allclose(result, expected, rtol=1e-15, atol=0)


_UNIT = np.finfo(float).smallest_subnormal


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize(
    "rate, duration, center, expected",
    [
        (0.25, 2844.0, 1.5001382836657022e-15, [0, 0, 1]),
        (0.25, 2976.0, 0.32199505137990636, [0, 1, 1]),
        (0.1, 7440.0, 0.32199505137991963, [0, 0, 1]),
        (0.25, 5800.0, 1.3175084853168172e306, [0, 0, 1]),
        (0.25, 188.0, float.fromhex("0x1.bfc951eb8bb76p-1008"), [0, 1, 1]),
        (1.0, 61.0, 7.668634822431087e-298, [0, 0, 1]),
        (0.25, 144.0, float.fromhex("0x1.6f990395d8a19p-1022"), [1, 2, 2]),
        (0.7, 56.0, float.fromhex("0x1.19d0d0c842307p-1017"), [1, 1, 2]),
    ],
)
def test_deep_dilution_midpoint(direct, rate, duration, center, expected):
    """A rounded factor can lose or add a unit near a subnormal midpoint."""
    initial = np.array(
        [np.nextafter(center, 0.0), center, np.nextafter(center, np.inf)]
    )
    remaining = np.array([_survivors(x, duration, rate) for x in initial])
    assert module.get_dilution_step(rate, center, duration) == remaining[1]
    np.testing.assert_array_equal(remaining, np.array(expected) * _UNIT)
    np.testing.assert_array_equal(
        module.get_dilution_step(rate, initial, duration), remaining
    )
    aerosol = tracer_state(volume=1.0)
    particles = aerosol.particles
    particles.population[:] = initial[1:]
    aerosol.gas.concentration[:] = initial
    masses = particles.masses.copy()
    strategy = DilutionStrategy(rate)
    step = strategy.step if direct else Dilution(strategy).execute
    step(aerosol, duration)
    np.testing.assert_array_equal(aerosol.gas.concentration[0], remaining)
    np.testing.assert_array_equal(particles.population[0], remaining[1:])
    live = remaining[1:] > 0
    np.testing.assert_array_equal(particles.masses, masses * live[:, None])
    np.testing.assert_array_equal(particles.charge, [[1.0, -2.0]] * live)
    np.testing.assert_array_equal(
        aerosol.fields["lab.scalar"], [[3.0, 4.0]] * live
    )
    request = (
        masses[:, :1],
        np.array([[2.0]]),
        np.zeros((1, 1)),
        np.array([1]),
    )
    if live[0]:
        with pytest.raises(ValueError, match="free slot capacity"):
            activate_slots(particles, *request)
    else:
        np.testing.assert_array_equal(activate_slots(particles, *request), [1])


def test_deep_dilution_skips_unambiguous_products(monkeypatch):
    """Keep ordinary products and guaranteed zeros out of Decimal."""

    def unexpected(*args):
        pytest.fail("No high-precision product is needed")

    monkeypatch.setattr(module, "_deep_survivors", unexpected)
    initial = np.array([-0.0, 1e-305, 1e-303, 1e18])
    with np.errstate(under="ignore"):
        ordinary = initial * np.exp(-47.0)
    with np.errstate(all="raise"):
        actual = module.get_dilution_step(
            0.25, initial, np.array([[188.0], [3200.0]])
        )
    np.testing.assert_array_equal(actual[0], ordinary)
    np.testing.assert_array_equal(actual[1], 0.0)
    assert np.all(np.signbit(actual[:, 0]))


def test_deep_dilution_mixed_midpoints():
    """Preserve pair order when two different products round to depth 744."""
    rate = np.array([0.25, 0.1, 0.25, 0.0])
    duration = np.array([2976.0, 7440.0, 2976.0, 1.0])
    initial = np.array(
        [0.32199505137990636, 0.32199505137991963, 0.3219950513799063, 4.0]
    )
    with localcontext() as context:
        context.prec = 120
        expected = [
            float(Decimal(x) * (-Decimal(a) * Decimal(t)).exp())
            for a, x, t in zip(rate, initial, duration, strict=True)
        ]
    np.testing.assert_array_equal(
        module.get_dilution_step(rate, initial, duration), expected
    )


@pytest.mark.parametrize(
    "rate, duration, lower",
    [
        (0.1, 7109.999999999997, 13.512044430652587),
        (0.7, 900 / 0.7, 1.6307152939928336e83),
    ],
)
def test_deep_dilution_adjacent_counts(rate, duration, lower):
    """Keep adjacent inputs ordered just above the smallest normal result."""
    initial = np.array([lower, np.nextafter(lower, np.inf)])
    expected = [_survivors(x, duration, rate) for x in initial]
    actual = module.get_dilution_step(rate, initial, duration)
    assert np.finfo(float).tiny <= actual[0] <= actual[1]
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize(
    "rate, initial, first_dt, later_steps, expected_first",
    [
        (0.25, 1.0151081975699195e-15, 2836.0, (6.0,), 3 * _UNIT),
        (0.25, 6.090649185419516e-16, 2836.0, (4.0,), 2 * _UNIT),
        (0.25, 5.551115123126262e-16, 2833.5856741290568, (6.0,), 3 * _UNIT),
        (0.25, 17.580334125170118, 2836.0, (156.0,), 2.1391412153035075e-307),
        (
            0.25,
            19.40233048072446,
            2844.0,
            (144.0, 4.0),
            float.fromhex("0x1.6f990395d8a19p-1022"),
        ),
        (
            0.25,
            387232.6282693328,
            2844.0,
            (188.0,),
            float.fromhex("0x1.bfc951eb8bb76p-1008"),
        ),
        (
            0.1,
            13.512044430652589,
            7109.999999999997,
            (367.36800569678104,),
            2.2250738585094405e-308,
        ),
        (
            0.25,
            1.5223409124884577e18,
            2984.0,
            (164.0,),
            1.5806234443412305e-306,
        ),
        (
            0.7,
            2.007687148637218e27,
            1100.0,
            (54.28571428571429,),
            7.869460748726557e-308,
        ),
    ],
)
def test_deep_dilution_rounds_once_before_next_step(
    direct, rate, initial, first_dt, later_steps, expected_first
):
    """One spacing of error in a normal or subnormal can free a live slot."""
    first = _survivors(initial, first_dt, rate)
    assert first == expected_first
    assert module.get_dilution_step(rate, initial, first_dt) == first
    aerosol = tracer_state(volume=1.0)
    particles = aerosol.particles
    particles.population[:] = initial
    aerosol.gas.concentration[:] = initial
    masses = particles.masses.copy()
    strategy = DilutionStrategy(rate)
    step = strategy.step if direct else Dilution(strategy).execute

    expected = initial
    for duration in (first_dt, *later_steps):
        expected = _survivors(expected, duration, rate)
        step(aerosol, duration)
        np.testing.assert_array_equal(particles.population, expected)
        np.testing.assert_array_equal(aerosol.gas.concentration, expected)
        np.testing.assert_array_equal(particles.masses, masses)
        np.testing.assert_array_equal(particles.charge, [[1.0, -2.0]])
        np.testing.assert_array_equal(
            aerosol.fields["lab.scalar"], [[3.0, 4.0]]
        )
    assert expected == _UNIT

    request = (
        masses[:, :1],
        np.array([[2.0]]),
        np.zeros((1, 1)),
        np.array([1]),
    )
    with pytest.raises(ValueError, match="free slot capacity"):
        activate_slots(particles, *request)

    step(aerosol, 1.0 / rate)
    np.testing.assert_array_equal(particles.population, 0.0)
    np.testing.assert_array_equal(aerosol.gas.concentration, 0.0)
    np.testing.assert_array_equal(particles.masses, 0.0)
    np.testing.assert_array_equal(particles.charge, 0.0)
    np.testing.assert_array_equal(aerosol.fields["lab.scalar"], 0.0)
    np.testing.assert_array_equal(activate_slots(particles, *request), [1])


@pytest.mark.parametrize(
    "times, highest",
    [
        ([2836.0, 7440.0, 900.0 / 0.7, 1400.0], 2**51),
        ([144.0, 438.0, 56.0, 61.0], 2**41),
    ],
)
def test_deep_dilution_positive_midpoints(times, highest):
    """Check both sides of multiple subnormal boundaries with mixed rates."""
    rates = np.array([0.25, 0.1, 0.7, 1.0])
    initial, expected = [], []
    with localcontext() as context:
        context.prec = 120
        unit = Decimal(2) ** -1074
        for rate, dt in zip(rates, times, strict=True):
            factor = (-Decimal(rate) * Decimal(dt)).exp()
            row = []
            for count in (1, 2, 7, 99, 2**30, highest):
                center = float(
                    (Decimal(count) + Decimal("0.5")) * unit / factor
                )
                row.extend(
                    [
                        np.nextafter(center, 0.0),
                        center,
                        np.nextafter(center, np.inf),
                    ]
                )
            initial.append(row)
            expected.append([float(Decimal(x) * factor) for x in row])
    actual = module.get_dilution_step(
        rates[:, None], np.array(initial), np.array(times)[:, None]
    )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "initial, depth, emin, emax",
    [
        (0.32199505138006734, 744, -308, 308),
        (1.317508485317476e306, 1450, -383, 384),
    ],
)
def test_deep_dilution_decimal_defaults(
    initial, depth, emin, emax, monkeypatch
):
    """Preserve the survivor and leave both Decimal contexts unchanged."""
    expected = _survivors(initial, depth)
    assert expected == np.finfo(float).smallest_subnormal
    with monkeypatch.context() as patch, localcontext() as caller:
        patch.setattr(DefaultContext, "Emin", emin)
        patch.setattr(DefaultContext, "Emax", emax)
        patch.setattr(DefaultContext, "rounding", ROUND_DOWN)
        caller.prec = 7
        caller.traps[Inexact] = True
        caller.clear_flags()
        result = module.get_dilution_step(0.25, initial, 4.0 * depth)
        assert caller.prec == 7 and caller.traps[Inexact]
        assert not any(caller.flags.values())
        assert (DefaultContext.Emin, DefaultContext.Emax) == (emin, emax)
        assert DefaultContext.rounding == ROUND_DOWN
    assert result == expected


@pytest.mark.parametrize("depth", [745, 746, 750, 800])
@pytest.mark.parametrize("sub_steps", [1, 2, 4])
def test_deep_dilution_resolved(depth, sub_steps):
    """Retire only true zeros and account for lost tracer once."""
    aerosol = tracer_state(volume=1.0)
    particles = aerosol.particles
    particles.population[:] = [[1e18, 8.0]]
    aerosol.fields["lab.scalar"][:] = [[3e-18, 4.0]]
    aerosol.gas.concentration[:] = [[1e18, 1e-6, 0.0]]
    counts = np.array([[_survivors(n, depth) for n in (1e18, 8.0)]])
    gas = [[_survivors(1e18, depth), 0.0, 0.0]]
    properties = (
        particles.masses,
        particles.charge,
        aerosol.fields["lab.scalar"],
    )
    expected = [values.copy() for values in properties]
    for values in expected:
        values[counts == 0] = 0

    Dilution(DilutionStrategy(0.25)).execute(
        aerosol, 4.0 * depth, sub_steps=sub_steps
    )

    np.testing.assert_allclose(particles.population, counts, rtol=1e-15, atol=0)
    np.testing.assert_allclose(
        aerosol.gas.concentration, gas, rtol=1e-15, atol=0
    )
    for actual, wanted in zip(properties, expected, strict=True):
        np.testing.assert_array_equal(actual, wanted)
    np.testing.assert_array_equal(
        aerosol.fields.inventory_changes("lab.scalar")["removal"],
        [3.0 + 4.0 * 8.0],
    )


@pytest.mark.parametrize("volume", [0.25, 4.0])
def test_direct_then_runnable_dilution_counts_each_loss_once(volume):
    """One direct and two runnable half-lives close each per-box budget."""
    aerosol = tracer_state(volume)
    strategy = DilutionStrategy(np.log(2.0))
    fields = aerosol.fields
    held = [(name, array, array.copy()) for name, array in fields.items()]
    gas = aerosol.gas.concentration.copy()

    def check_budget(remaining):
        np.testing.assert_array_equal(
            aerosol.particles.population, np.array([[4, 8]]) * remaining
        )
        np.testing.assert_array_equal(
            aerosol.gas.concentration, gas * remaining
        )
        for name, array, values in held:
            assert fields[name] is array
            np.testing.assert_array_equal(array, values)
            initial = np.array([44] if name == "lab.scalar" else [[20, 28]])
            changes = fields.inventory_changes(name)
            np.testing.assert_array_equal(changes["source"], 0)
            np.testing.assert_array_equal(
                changes["removal"], initial * (1 - remaining)
            )

    assert strategy.step(aerosol, 1.0) is aerosol
    check_budget(0.5)
    Dilution(strategy).execute(aerosol, 2.0, sub_steps=2)
    check_budget(0.125)


def test_direct_dilution_no_loss_and_complete_loss():
    """No-ops preserve prior removals and retirement clears slot values."""
    aerosol = tracer_state()
    Dilution(DilutionStrategy(np.log(2.0))).execute(aerosol, 1.0)
    before = snapshots(aerosol)
    DilutionStrategy(0.0).step(aerosol, 1.0)
    DilutionStrategy(1.0).step(aerosol, 0.0)
    for array, values in before:
        np.testing.assert_array_equal(array, values)
    DilutionStrategy(1000.0).step(aerosol, 1.0)
    np.testing.assert_array_equal(aerosol.particles.population, 0)
    for name, total in (("lab.scalar", [44]), ("lab.vector", [[20, 28]])):
        np.testing.assert_array_equal(aerosol.fields[name], 0)
        np.testing.assert_array_equal(
            aerosol.fields.inventory_changes(name)["removal"], total
        )


def test_runnable_accounts_for_overridden_dilution_step():
    """A subclass can change counts without calling the base step."""

    class HalfLoss(DilutionStrategy):
        def step(self, aerosol, time_step):
            aerosol.particles.population *= 0.5
            aerosol.gas.concentration *= 0.5
            return aerosol

    aerosol = tracer_state()
    Dilution(HalfLoss(np.log(2.0))).execute(aerosol, 1.0)
    np.testing.assert_array_equal(
        aerosol.fields.inventory_changes("lab.scalar")["removal"], [22]
    )


@pytest.mark.parametrize("fail", [False, True])
def test_dilution_removal_ownership_follows_views_only_during_advance(fail):
    """A nested view shares the runnable's sink, while a copy owns its own."""
    retained = []

    class ViewLoss(DilutionStrategy):
        def step(self, aerosol, time_step):
            view = Aerosol(
                particles=aerosol.particles,
                gas=aerosol.gas,
                environment=aerosol.environment,
                fields=aerosol.fields.box_view(0).box_view(0),
            )
            detached = _cpu_batch.detached(view)
            super().step(detached, time_step)
            np.testing.assert_array_equal(
                detached.fields.inventory_changes("lab.scalar")["removal"], [22]
            )
            retained.append(view)
            super().step(view, time_step)
            if fail:
                raise RuntimeError("discard staged box")
            return aerosol

    aerosol = tracer_state()
    process = Dilution(ViewLoss(np.log(2.0)))
    if fail:
        before = snapshots(aerosol)
        with pytest.raises(RuntimeError, match="discard staged box"):
            process.execute(aerosol, 1.0)
        for array, values in before:
            np.testing.assert_array_equal(array, values)
    else:
        process.execute(aerosol, 1.0)
        np.testing.assert_array_equal(aerosol.particles.population, [[2, 4]])
        np.testing.assert_array_equal(
            aerosol.fields.inventory_changes("lab.scalar")["removal"], [22]
        )
        np.testing.assert_array_equal(
            aerosol.fields.inventory_changes("lab.vector")["removal"],
            [[10, 14]],
        )

    # The retained view is private staged state. A later direct step on it
    # must record its own loss, even if the driver abandoned the first step.
    DilutionStrategy(np.log(2.0)).step(retained[0], 1.0)
    np.testing.assert_array_equal(
        retained[0].fields.inventory_changes("lab.scalar")["removal"],
        [11 if fail else 33],
    )


@pytest.mark.parametrize("rate, remaining", [(np.log(2.0), 0.5), (1000.0, 0)])
def test_deepcopy_during_dilution_owns_later_removal(rate, remaining):
    """An input copy taken before delegation has independent accounting."""
    saved = []

    class CopyLoss(DilutionStrategy):
        def step(self, aerosol, time_step):
            saved.append(deepcopy(aerosol))
            return super().step(aerosol, time_step)

    aerosol = tracer_state()
    Dilution(CopyLoss(np.log(2.0))).execute(aerosol, 1.0)
    copy = saved[0]
    DilutionStrategy(rate).step(copy, 1.0)
    np.testing.assert_array_equal(
        copy.particles.population, np.array([[4, 8]]) * remaining
    )
    for name, total in (("lab.scalar", [44]), ("lab.vector", [[20, 28]])):
        np.testing.assert_array_equal(
            copy.fields.inventory_changes(name)["removal"],
            np.array(total) * (1 - remaining),
        )
        np.testing.assert_array_equal(
            copy.fields[name], aerosol.fields[name] if remaining else 0
        )
        np.testing.assert_array_equal(
            aerosol.fields.inventory_changes(name)["removal"],
            np.array(total) / 2,
        )


@pytest.mark.parametrize("rate, removed", [(np.log(2.0), 22), (1000.0, 44)])
def test_snapshot_after_dilution_execute_has_committed_budget(rate, removed):
    """Published copies include removal and can continue independently."""
    aerosol = tracer_state()
    Dilution(DilutionStrategy(rate)).execute(aerosol, 1.0)
    result = deepcopy(aerosol)
    values = result.fields["lab.scalar"]
    np.testing.assert_array_equal(values, [[3, 4]] if removed == 22 else 0)
    assert np.sum(result.particles.population * values) == 44 - removed
    np.testing.assert_array_equal(
        result.fields.inventory_changes("lab.scalar")["removal"], [removed]
    )
    DilutionStrategy(np.log(2.0)).step(result, 1.0)
    np.testing.assert_array_equal(
        result.fields.inventory_changes("lab.scalar")["removal"],
        [removed + (44 - removed) / 2],
    )
    np.testing.assert_array_equal(
        aerosol.fields.inventory_changes("lab.scalar")["removal"], [removed]
    )


def test_nested_dilution_runnable_refuses_shared_additive_ledger():
    """An override must delegate the same box to a strategy, not a driver."""

    class NestedLoss(DilutionStrategy):
        def step(self, aerosol, time_step):
            inner = Dilution(DilutionStrategy(self.coefficient))
            np.testing.assert_array_equal(
                inner.rate(aerosol)[0], self.rate(aerosol)
            )
            return inner.execute(aerosol, time_step)

    aerosol = tracer_state()
    before = snapshots(aerosol)
    with pytest.raises(ValueError, match=r"nested Dilution.*strategy\.step"):
        Dilution(NestedLoss(np.log(2.0))).execute(aerosol, 1.0)
    for array, values in before:
        np.testing.assert_array_equal(array, values)


def test_callback_protected_removal_requires_separate_dilution():
    """Declaring a tracer write cannot publish a native removal inventory."""
    aerosol = tracer_state()
    strategy = DilutionStrategy(np.log(2.0))

    def loss(box, **kwargs):
        strategy.step(box, 1.0)

    callback = FunctionProcess(
        loss,
        name="loss",
        writes=("particles.population", "gas.concentration", "lab.scalar"),
    )
    before = snapshots(aerosol)
    with pytest.raises(ValueError, match="removal.*separate Dilution"):
        callback.execute(aerosol, 1.0)
    for array, values in before:
        np.testing.assert_array_equal(array, values)

    def observe(box, **kwargs):
        np.testing.assert_array_equal(
            box.fields.inventory_changes("lab.scalar")["removal"], [22]
        )

    observer = FunctionProcess(observe, name="observe", reads=("lab.scalar",))
    (Dilution(strategy) | observer).execute(aerosol, 1.0)
    np.testing.assert_array_equal(aerosol.particles.population, [[2, 4]])


def test_direct_sequence_keeps_dilution_when_following_callback_fails():
    """The next process can be retried without a second dilution step."""
    aerosol = tracer_state()
    gas = aerosol.gas.concentration.copy()

    def fail(box, **kwargs):
        raise RuntimeError("callback failed")

    sequence = Dilution(DilutionStrategy(np.log(2.0))) | FunctionProcess(
        fail, name="observe"
    )
    with pytest.raises(RuntimeError, match="callback failed"):
        sequence.execute(aerosol, 1.0)
    np.testing.assert_array_equal(aerosol.particles.population, [[2, 4]])
    np.testing.assert_array_equal(aerosol.gas.concentration, gas / 2)
    np.testing.assert_array_equal(
        aerosol.fields.inventory_changes("lab.scalar")["removal"], [22]
    )


def test_partial_dilution_preserves_read_only_passive_tags_in_callback():
    """A custom count and gas writer need not declare surviving slot labels."""
    aerosol = state()
    aerosol.particles.population[:] = [[4, 8]]
    tags = np.array([[10, 20]], dtype=np.int64)
    aerosol.fields.add(
        FieldSpec("lab.tag", ("box", "particle"), "id", dtype="int64"), tags
    )

    def loss(box, **kwargs):
        assert not box.fields["lab.tag"].flags.writeable
        DilutionStrategy(np.log(2.0)).step(box, 1.0)

    gas = aerosol.gas.concentration.copy()
    FunctionProcess(
        loss, name="loss", writes=("particles.population", "gas.concentration")
    ).execute(aerosol, 1.0)
    np.testing.assert_array_equal(aerosol.particles.population, [[2, 4]])
    np.testing.assert_array_equal(aerosol.gas.concentration, gas / 2)
    np.testing.assert_array_equal(aerosol.fields["lab.tag"], tags)

    aerosol.fields["lab.tag"].flags.writeable = False
    before = snapshots(aerosol)
    with pytest.raises(ValueError, match="lab.tag must be writable"):
        DilutionStrategy(1000.0).step(aerosol, 1.0)
    for array, values in before:
        np.testing.assert_array_equal(array, values)


def test_direct_dilution_writes_only_changed_field_destinations():
    """Partial loss writes removal, leaving values and source ledgers alone."""
    aerosol = tracer_state()
    for _, values in aerosol.fields.items():
        values.flags.writeable = False
    for name, ledger in aerosol.fields.transaction_arrays():
        if name.startswith("__field_ledger__.source."):
            ledger.flags.writeable = False
    DilutionStrategy(np.log(2.0)).step(aerosol, 1.0)
    np.testing.assert_array_equal(
        aerosol.fields.inventory_changes("lab.vector")["removal"], [[10, 14]]
    )
    for _, ledger in aerosol.fields.transaction_arrays():
        ledger.flags.writeable = False
    DilutionStrategy(0.0).step(aerosol, 1.0)
    before = snapshots(aerosol)
    with pytest.raises(ValueError, match="removal.*must be writable"):
        DilutionStrategy(np.log(2.0)).step(aerosol, 1.0)
    for array, values in before:
        np.testing.assert_array_equal(array, values)


@pytest.mark.parametrize("failure", ["overflow", "alias", "readonly"])
def test_direct_dilution_rejects_invalid_field_updates_atomically(failure):
    """Field admission and finite ledger checks precede native writes."""
    aerosol = tracer_state()
    if failure == "overflow":
        aerosol.fields["lab.vector"][0, 1, 1] = np.finfo(float).max
    elif failure == "alias":
        aerosol.particles.population = aerosol.fields["lab.scalar"]
    else:
        aerosol.fields["lab.vector"].flags.writeable = False
    before = snapshots(aerosol)
    with pytest.raises(ValueError):
        rate = 1000.0 if failure == "readonly" else np.log(2.0)
        DilutionStrategy(rate).step(aerosol, 1.0)
    for array, values in before:
        np.testing.assert_array_equal(array, values)


def test_direct_dilution_rolls_back_failed_ledger_write(monkeypatch):
    """A late failure restores counts, gas, retired values and both ledgers."""
    aerosol = tracer_state()
    before = snapshots(aerosol)
    ledger = dict(aerosol.fields.transaction_arrays())[
        "__field_ledger__.removal.lab.vector"
    ]
    original = np.copyto

    def write(target, values):
        original(target, values)
        if target is ledger:
            raise RuntimeError("ledger write failed")

    monkeypatch.setattr(np, "copyto", write)
    with pytest.raises(RuntimeError, match="ledger write failed"):
        DilutionStrategy(1000.0).step(aerosol, 1.0)
    for array, values in before:
        np.testing.assert_array_equal(array, values)


def test_runnable_dilution_rejects_late_box_overflow_before_publication():
    """A failed second box leaves both budgets intact for a single retry."""
    aerosol = _make_aerosol(n_boxes=2)
    aerosol.fields.add(
        FieldSpec(
            "lab.scalar", ("box", "particle"), "fg", particle_policy="additive"
        ),
        np.array([[3.0, 4.0], [1.0, np.finfo(float).max]]),
    )
    before = snapshots(aerosol)
    process = Dilution(DilutionStrategy(np.log(2.0)))
    with pytest.raises(ValueError, match="inventory ledger must be finite"):
        process.execute(aerosol, 1.0)
    for array, values in before:
        np.testing.assert_array_equal(array, values)
    aerosol.fields["lab.scalar"][1, 1] = 2.0
    process.execute(aerosol, 1.0)
    np.testing.assert_array_equal(
        aerosol.fields.inventory_changes("lab.scalar")["removal"], [22, 10]
    )


@pytest.mark.parametrize(
    "kind,volume",
    [
        ("discrete", 1.0),
        ("continuous_pdf", 1.0),
        ("particle_resolved", 0.25),
        ("particle_resolved", 1.0),
        ("particle_resolved", 4.0),
    ],
)
@pytest.mark.parametrize("mask", [[False, True, True], [False] * 3, [True] * 3])
def test_native_all_gas_decay_and_measure_correct_rate(kind, volume, mask):
    """Raw density or counts decay once; resolved rates use N/V exactly once."""
    aerosol = state(volume, kind)
    aerosol.gas.partitioning[:] = mask
    before = snapshots(aerosol)
    old_counts = aerosol.particles.population.copy()
    old_gas = aerosol.gas.concentration.copy()
    process = Dilution(DilutionStrategy(0.25))
    np.testing.assert_allclose(
        process.rate(aerosol), -0.25 * old_counts / volume, rtol=1e-15
    )
    assert process.execute(aerosol, 4.0, 4) is aerosol
    np.testing.assert_allclose(
        aerosol.particles.population,
        old_counts * np.exp(-1),
        rtol=1e-12,
        atol=0,
    )
    np.testing.assert_allclose(
        aerosol.gas.concentration, old_gas * np.exp(-1), rtol=1e-12, atol=0
    )
    for array, values in before:
        if (
            array is not aerosol.particles.population
            and array is not aerosol.gas.concentration
        ):
            np.testing.assert_array_equal(array, values)


@pytest.mark.parametrize(
    "failure", ["nan_gas", "nan_counts", "volume", "readonly", "alias"]
)
@pytest.mark.parametrize("time", [0.0, 2.0])
def test_native_rejections_leave_every_array_unchanged(failure, time):
    """All-source admission runs even on no-op calls."""
    aerosol = state()
    if failure == "nan_gas":
        aerosol.gas.concentration[0, 0] = np.nan
    elif failure == "nan_counts":
        aerosol.particles.population[0, 0] = np.nan
    elif failure == "volume":
        aerosol.particles.volume[0] = 0
    elif failure == "readonly":
        aerosol.gas.concentration.flags.writeable = False
    else:
        aerosol.particles.charge = aerosol.particles.population.view()
    before = snapshots(aerosol)
    with pytest.raises(ValueError):
        Dilution(DilutionStrategy(0.25)).execute(aerosol, time, 2)
    for array, values in before:
        np.testing.assert_array_equal(array, values)


def test_failed_later_substep_restores_its_entry_and_keeps_prior_commit(
    monkeypatch,
):
    """A partially failing writer is rolled back without undoing an earlier step."""
    aerosol = state()
    original = module.np.copyto
    calls = []
    error = RuntimeError("second substep gas write")
    before_counts = aerosol.particles.population.copy()
    before_gas = aerosol.gas.concentration.copy()

    def write(target, values):
        if (
            target is aerosol.particles.population
            or target is aerosol.gas.concentration
        ):
            calls.append(target)
        original(target, values)
        if len(calls) == 4:
            raise error

    monkeypatch.setattr(module.np, "copyto", write)
    with pytest.raises(RuntimeError) as caught:
        Dilution(DilutionStrategy(0.25)).execute(aerosol, 4.0, 4)
    assert caught.value is error
    assert len(calls) == 4
    np.testing.assert_allclose(
        aerosol.particles.population,
        before_counts * np.exp(-0.25),
        rtol=1e-15,
    )
    np.testing.assert_allclose(
        aerosol.gas.concentration, before_gas * np.exp(-0.25), rtol=1e-15
    )


def test_rollback_failure_chains_original_error(monkeypatch):
    """An unexpected inability to restore is diagnostic context, not replacement."""
    aerosol = state()
    original = module.np.copyto
    error = RuntimeError("writer failure")

    def write(target, values):
        original(target, values)
        if target is aerosol.gas.concentration:
            target.flags.writeable = False
            raise error

    monkeypatch.setattr(module.np, "copyto", write)
    with pytest.raises(RuntimeError) as caught:
        DilutionStrategy(0.25).step(aerosol, 1.0)
    assert caught.value is error
    assert isinstance(caught.value.__cause__, ValueError)


def test_invalid_candidate_rejects_before_any_writer(monkeypatch):
    """A faulty candidate calculation cannot bypass transactional preflight."""
    aerosol = state()
    before = snapshots(aerosol)
    monkeypatch.setattr(
        module, "get_dilution_step", lambda *args: np.array([-1.0])
    )
    with pytest.raises(ValueError, match="candidate"):
        DilutionStrategy(0.25).step(aerosol, 1.0)
    for array, values in before:
        np.testing.assert_array_equal(array, values)
