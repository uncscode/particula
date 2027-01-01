"""Direct split cycles share elapsed time across statistical particle steps."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
from particula import Aerosol, CPUExecutionContext
from particula.dynamics import (
    CondensationIsothermalStaggered,
    CondensationLatentHeat,
    Dilution,
    DilutionStrategy,
    WallLoss,
)
from particula.dynamics.chemistry.tests.resolved_test import experiment
from particula.dynamics.chemistry.tests.statistical_test import (
    _fit,
    _get_gas_growth,
)
from particula.dynamics.coagulation.tests.statistical_coagulation_test import (
    _process,
)
from particula.dynamics.condensation.tests.statistical_condensation_test import (
    _make_case,
)
from particula.dynamics.tests.multibox_runnable_test import batch
from particula.dynamics.tests.statistical_loss_test import _wall_strategies
from particula.execution.cpu_simulation import CPUSimulation
from particula.execution.tests.nucleation_saturation_test import _case
from particula.gas import ConstantVaporPressureStrategy
from particula.particles import StatisticalParticleBox, StatisticalParticleData
from particula.particles.statistical_archive import (
    load_statistical_particles,
    save_statistical_particles,
)
from particula.runnable import RunnableABC, RunnableSequence


def _two_boxes():
    """One growing population and one depleted box below the source gate."""
    single, source, growth = _case(False, transfer=True)
    state = batch(single)
    particles = state.particles
    particles.masses[1] = 0
    particles.population[1] = 0
    state.particles = StatisticalParticleData.from_resolved(
        particles,
        species=("A", "B"),
        water_index=2,
        capacity=16,
        buffer_capacity=8,
    )
    state.particles.boxes[0].clock = 20.0
    state.particles.boxes[1].clock = 7.0
    source.commit_config = replace(
        source.commit_config,
        requested_scale=np.ones(2),
        minimum_scale=np.ones(2),
        minimum_volume=np.full(2, 0.001),
    )
    return state, growth, source


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("steps, dt", [(1, 1.0), (4, 2.0**-10)])
def test_split_clock_and_archive_continuation(tmp_path, reverse, steps, dt):
    """Each box advances from its own clock, even across an archive reload."""
    state, growth, source = _two_boxes()
    sequence = source | growth if reverse else growth | source
    owner = CPUSimulation(state, sequence, time=20.0, time_step=dt)
    gas = state.gas.concentration.copy()
    initial_count = state.particles.population[0].sum()
    for segment in range(2):
        if segment:
            path = tmp_path / "particles.npz"
            save_statistical_particles(path, state.particles)
            state.particles = load_statistical_particles(path)
        elapsed = (segment + 1) * steps * dt
        sequence.execute(state, steps * dt, sub_steps=steps, time=owner.time)
        for _ in range(steps):
            owner.step(20.0 + elapsed)
        managed = owner.snapshot()
        assert owner.time == 20.0 + elapsed
        for result in (managed, state):
            assert [box.clock for box in result.particles.boxes] == [
                20.0 + elapsed,
                7.0 + elapsed,
            ]
        np.testing.assert_array_equal(
            state.gas.concentration, managed.gas.concentration
        )
        np.testing.assert_array_equal(
            state.environment.saturation_ratio,
            managed.environment.saturation_ratio,
        )
        np.testing.assert_array_equal(
            state.particles.population, managed.particles.population
        )
        if reverse and steps == 1 and segment == 0:
            # 64 molecules/m³ × 0.25/s × 1 s × 0.25 m³ gives four births.
            assert state.particles.population[0].sum() == initial_count + 4
        mass = state.particles.species_mass_inventory
        np.testing.assert_array_equal(
            mass, managed.particles.species_mass_inventory
        )
        assert state.particles.population[1].sum() == 0
        np.testing.assert_array_equal(state.gas.concentration[1], gas[1])
        # A starts entirely in the gas. Account for transfer and births in kg.
        assert mass[0, 0] > 0
        np.testing.assert_allclose(
            mass[0, 0],
            (gas[0, 2] - state.gas.concentration[0, 2]) * 0.25,
            rtol=1e-12,
            atol=0,
        )


def test_standalone_and_zero_duration():
    """Separate calls cover separate intervals. Zero time preserves boxes."""
    state, source, growth = _case(True)
    growth.execute(state, 1)
    assert state.particles.boxes[0].clock == 1
    source.execute(state, 1)
    boxes = state.particles.boxes
    assert boxes[0].clock == 2
    assert state.particles.population.sum() == pytest.approx(6)
    (growth | source).execute(state, 0)
    assert state.particles.boxes is boxes
    assert boxes[0].clock == 2


@pytest.mark.parametrize("first", [False, True])
def test_rejected_source_keeps_only_committed_time(first):
    """A rejected gate retains earlier dilution and growth in this substep."""
    state, source, growth = _case(True)
    state.gas.concentration[:, 2] *= 4
    dilution = Dilution(DilutionStrategy(np.log(2)))
    sequence = source | growth if first else dilution | (growth | source)
    with pytest.raises(ValueError, match="saturation outside validity domain"):
        sequence.execute(state, 2, sub_steps=2)
    assert state.particles.boxes[0].clock == (0 if first else 1)
    assert state.particles.population.sum() == pytest.approx(2 if first else 1)
    assert state.environment.saturation_ratio[0, 2] == 2


def test_gas_only_leaves_preserve_particle_time():
    """Gas kinetics alone leave clocks untouched, including after growth."""
    state, chemistry, growth = _get_gas_growth()
    (RunnableSequence() | chemistry).execute(state, 0.01)
    assert state.particles.boxes[0].clock == 0
    (growth | chemistry).execute(state, 0.01)
    assert state.particles.boxes[0].clock == 0.01


def test_last_representable_unit_step():
    """Both leaves can advance one second only from the shared start."""
    state, source, growth = _case(True)
    state.particles.boxes[0].clock = float(2**53 - 1)
    (growth | source).execute(state, 1)
    assert state.particles.boxes[0].clock == 2**53
    with pytest.raises(ValueError, match="source clock cannot advance"):
        (source | growth).execute(state, 1)


@pytest.mark.parametrize("offset", [0, 1, 3])
@pytest.mark.parametrize(
    "kind,array",
    [
        (int, False),
        (np.int64, False),
        (np.uint64, False),
        (np.int64, True),
        (np.uint64, True),
    ],
)
def test_integer_start_compared_against_exact_endpoint(kind, array, offset):
    """Native addition may stall, round back, or advance by exactly one."""
    state, growth, source = _two_boxes()
    boxes = state.particles.boxes
    start = 2**53 + offset
    boxes[0].clock = np.array(start, dtype=kind) if array else kind(start)
    gas = state.gas.concentration.copy()
    sequence = growth | source
    if offset == 3:
        sequence.execute(state, 1)
        first, second = state.particles.boxes
        assert first.clock.as_integer_ratio() == (start + 1, 1)
        assert second.clock == 8
        assert state.gas.concentration[0, 2] < gas[0, 2]
        return
    with pytest.raises(ValueError, match="condensation clock cannot advance"):
        sequence.execute(state, 1)
    assert state.particles.boxes is boxes
    assert int(boxes[0].clock) == start
    assert boxes[1].clock == 7
    assert source.last_statistical_source is None
    np.testing.assert_array_equal(state.gas.concentration, gas)


@pytest.mark.parametrize("array", [False, True])
def test_extended_clock_advances_by_one_representable_tick(array):
    """The comparison must preserve even a tick below float64 resolution."""
    state, _, growth = _case(True)
    start = np.longdouble(20)
    state.particles.boxes[0].clock = np.array(start) if array else start
    (growth | Dilution(DilutionStrategy(0))).execute(
        state, float(np.spacing(start))
    )
    clock = state.particles.boxes[0].clock
    assert (
        clock.as_integer_ratio()
        == np.nextafter(start, np.longdouble(21)).as_integer_ratio()
    )


def test_observer_sees_accepted_particle_clocks():
    """A custom snapshot between split processes retains committed time."""
    state, growth, source = _two_boxes()
    snapshots = []

    class Observe(RunnableABC):
        def execute(self, aerosol, time_step, sub_steps=1):
            snapshots.append(aerosol.particles.copy())
            return aerosol

    (growth | Observe() | source).execute(state, 2, sub_steps=2)
    assert [[box.clock for box in p.boxes] for p in snapshots] == [
        [21, 8],
        [22, 9],
    ]
    assert [box.clock for box in state.particles.boxes] == [22, 9]


@pytest.mark.parametrize("before_growth", [False, True])
def test_particle_replacement_preserves_split_time(before_growth):
    """A validated copy can replace the original before or between leaves."""
    state, growth, source = _two_boxes()
    original = state.particles

    class ReplaceParticles(RunnableABC):
        def execute(self, aerosol, time_step, sub_steps=1):
            aerosol.particles = aerosol.particles.copy()
            return aerosol

    replace_particles = ReplaceParticles()
    sequence = (
        replace_particles | growth
        if before_growth
        else growth | replace_particles
    )
    (sequence | source).execute(state, 1)
    assert state.particles is not original
    assert [box.clock for box in state.particles.boxes] == [21, 8]
    assert [box.clock for box in original.boxes] == (
        [20, 7] if before_growth else [21, 8]
    )


def test_override_can_supply_a_different_box_clock():
    """Only the box continuing its accepted interval shares the old start."""
    state, growth, source = _two_boxes()

    class ResetOneBox(Dilution):
        def execute(self, aerosol, time_step, sub_steps=1):
            particles = aerosol.particles.copy()
            assert [box.clock for box in particles.boxes] == [21, 8]
            particles.boxes[1].clock = 40.0
            aerosol.particles = particles
            return aerosol

    (growth | ResetOneBox(DilutionStrategy(0)) | source).execute(state, 1)
    assert [box.clock for box in state.particles.boxes] == [21, 41]


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("reject", [False, True])
def test_replacement_clocks_belong_to_physical_ids(shared, reject):
    """Sharing a box cannot change a sibling's start or a prior commit."""
    state, growth, source = _two_boxes()
    state.particles.boxes[1].clock = 19.0

    class DuplicateBox(RunnableABC):
        def execute(self, aerosol, time_step, sub_steps=1):
            particles = aerosol.particles.copy()
            first = particles.boxes[0]
            particles.boxes = (
                first,
                first if shared else particles.copy().boxes[0],
            )
            aerosol.particles = particles
            if reject:
                aerosol.gas.concentration[:, 2] *= 4
            self.particles = particles
            self.boxes = particles.boxes
            self.gas = aerosol.gas.concentration.copy()
            return aerosol

    duplicate = DuplicateBox()
    sequence = growth | duplicate | source
    if reject:
        with pytest.raises(
            ValueError, match="saturation outside validity domain"
        ):
            sequence.execute(state, 1)
        assert state.particles.boxes is duplicate.boxes
        np.testing.assert_array_equal(state.gas.concentration, duplicate.gas)
    else:
        sequence.execute(state, 1)
        # Growth ended at 21 and 20 s. Only ID 0 continues its interval.
        assert [box.clock for box in state.particles.boxes] == [21, 22]
    assert state.particles is duplicate.particles
    assert (duplicate.boxes[0] is duplicate.boxes[1]) is shared
    assert [box.clock for box in duplicate.boxes] == [21, 21]


@pytest.mark.parametrize(
    "kind", ["vector", "complex", "gas", "saturation", "scalar"]
)
def test_clock_validation_before_staging(kind):
    """Reusing a clock must preserve validation of the actual input storage."""
    state, growth, source = _two_boxes()

    class SetClock(RunnableABC):
        def execute(self, aerosol, time_step, sub_steps=1):
            self.boxes = aerosol.particles.boxes
            box = self.boxes[0]
            if kind in ("gas", "saturation"):
                field = (
                    aerosol.gas.concentration
                    if kind == "gas"
                    else aerosol.environment.saturation_ratio
                )
                field[0, 0] = box.clock
                box.clock = field[:1, :1].reshape(())
            elif kind == "complex":
                box.clock = complex(box.clock)
            else:
                box.clock = np.array(
                    [box.clock] if kind == "vector" else box.clock
                )
            self.clock = box.clock
            self.gas = aerosol.gas.concentration.copy()
            self.ratios = aerosol.environment.saturation_ratio.copy()
            return aerosol

    edit = SetClock()
    sequence = growth | edit | (source if kind == "saturation" else growth)
    if kind == "scalar":
        sequence.execute(state, 1)
        assert [box.clock for box in state.particles.boxes] == [21, 8]
    else:
        with pytest.raises(
            TypeError if kind == "complex" else ValueError,
            match="alias" if kind in ("gas", "saturation") else None,
        ):
            sequence.execute(state, 1)
        assert state.particles.boxes is edit.boxes
        np.testing.assert_array_equal(state.gas.concentration, edit.gas)
        np.testing.assert_array_equal(
            state.environment.saturation_ratio, edit.ratios
        )
    assert edit.boxes[0].clock is edit.clock
    np.testing.assert_array_equal(edit.clock, 21)


@pytest.mark.parametrize("dtype", [np.int64, np.float16, np.float64])
def test_loss_keeps_scalar_endpoint_after_array_clock_growth(dtype):
    """Growth normalizes a zero-dimensional clock before loss publishes."""
    state, _, growth = _case(True)
    original = np.array(20, dtype=dtype)
    state.particles.boxes[0].clock = original
    gas = state.gas.concentration.copy()
    loss = Dilution(DilutionStrategy(4 * np.log(2)))
    (growth | loss).execute(state, 0.25)

    clock = state.particles.boxes[0].clock
    assert type(clock) is type(original + 0.25)
    assert clock == 20.25
    assert original == 20
    assert state.particles.population.sum() == pytest.approx(1)
    np.testing.assert_allclose(state.gas.concentration, gas / 2, atol=0)
    np.testing.assert_allclose(loss.last_statistical_sink["number"], [1])


@pytest.mark.parametrize("grouped", [False, True])
def test_first_loss_keeps_native_array_casting(grouped):
    """An initial loss still performs its own in-place array addition."""
    state, _, _ = _case(True)
    loss = Dilution(DilutionStrategy(0.1))
    process = loss | loss if grouped else loss
    boxes = state.particles.boxes
    gas = state.gas.concentration.copy()
    boxes[0].clock = np.array(20)
    with pytest.raises(TypeError, match="Cannot cast"):
        process.execute(state, 0.25)
    assert state.particles.boxes is boxes
    assert loss.last_statistical_sink is None
    np.testing.assert_array_equal(state.gas.concentration, gas)

    boxes[0].clock = np.array(20, dtype=np.float32)
    process.execute(state, 0.25)
    clock = state.particles.boxes[0].clock
    assert isinstance(clock, np.ndarray) and clock.dtype == np.float32
    assert clock == 20.25
    assert boxes[0].clock == 20


@pytest.mark.parametrize("rate", [0.0, 1.0, 1e7])
@pytest.mark.parametrize("wall", [False, True])
def test_loss_compares_interval_before_endpoint_storage_conversion(rate, wall):
    """A narrower endpoint must not round the start during comparison."""

    class Rebox(RunnableABC):
        def execute(self, aerosol, time_step, sub_steps=1):
            box = aerosol.particles.boxes[0]
            assert box.clock == 20.25
            box.clock = np.float16(box.clock)
            return aerosol

    state, _, growth = _case(True)
    state.particles.boxes[0].clock = 20.249
    gas = state.gas.concentration.copy()
    if wall:
        strategy = _wall_strategies()[0]
        strategy.loss_coefficient_for_particles = (
            lambda radius, *_: np.full_like(radius, rate)
        )
        loss = WallLoss(strategy)
    else:
        loss = Dilution(DilutionStrategy(rate))
    (growth | Rebox() | loss | loss).execute(state, 0.001)
    boxes = state.particles.boxes
    clock = boxes[0].clock
    assert isinstance(clock, np.float16) and clock == 20.25
    survival = 0.0 if rate == 1e7 else np.exp(-rate * 0.001)
    assert state.particles.population.sum() == pytest.approx(2 * survival**2)
    expected_gas = gas if wall else gas * survival**2
    np.testing.assert_allclose(state.gas.concentration, expected_gas, atol=0)
    sink = loss.last_statistical_sink
    np.testing.assert_allclose(sink["number"], [2 * survival * (1 - survival)])

    # Another millisecond cannot advance the committed float16 clock.
    with pytest.raises(ValueError, match="clock cannot advance"):
        loss.execute(state, 0.001)
    assert state.particles.boxes is boxes
    assert loss.last_statistical_sink is sink
    np.testing.assert_allclose(state.gas.concentration, expected_gas, atol=0)


@pytest.mark.parametrize("reset", [False, True])
def test_rejected_loss_cannot_advance_a_shared_array_clock(reset):
    """Failure in a later box must leave the first box's clock untouched."""

    class SharedClock(np.ndarray):
        def __deepcopy__(self, memo):
            return self

    class SetClocks(RunnableABC):
        def execute(self, aerosol, time_step, sub_steps=1):
            self.boxes = aerosol.particles.boxes
            self.boxes[0].clock = shared
            self.boxes[1].clock = np.array(7)
            self.gas = aerosol.gas.concentration.copy()
            return aerosol

    state, growth, _ = _two_boxes()
    particles = state.particles
    particles.boxes = (particles.boxes[0], particles.copy().boxes[0])
    shared = np.array(20.0).view(SharedClock)
    edit = SetClocks()
    loss = Dilution(DilutionStrategy(0.1))
    if reset:
        sequence = growth | edit | loss
    else:
        edit.execute(state, 0.25)
        sequence = loss | loss
    with pytest.raises(TypeError, match="Cannot cast"):
        sequence.execute(state, 0.25)
    assert particles.boxes is edit.boxes
    assert edit.boxes[0].clock is shared and shared == 20
    assert edit.boxes[1].clock == 7
    assert loss.last_statistical_sink is None
    np.testing.assert_array_equal(state.gas.concentration, edit.gas)

    edit.boxes[1].clock = np.array(7.0)
    (loss | loss).execute(state, 0.25)
    assert [box.clock for box in particles.boxes] == [20.25, 7.25]
    assert shared == 20
    assert not np.shares_memory(shared, particles.boxes[0].clock)


def test_loss_requires_advance_of_the_shared_interval():
    """The last representable second succeeds, the next loss rejects."""
    state, _, growth = _case(True)
    state.particles.boxes[0].clock = float(2**53 - 1)
    loss = Dilution(DilutionStrategy(np.log(2)))
    sequence = growth | loss
    sequence.execute(state, 1)
    assert state.particles.boxes[0].clock == 2**53
    gas = state.gas.concentration.copy()
    sink = loss.last_statistical_sink
    with pytest.raises(ValueError, match="condensation clock cannot advance"):
        sequence.execute(state, 1)
    with pytest.raises(
        ValueError, match="statistical loss clock cannot advance"
    ):
        (loss | growth).execute(state, 1)
    assert state.particles.boxes[0].clock == 2**53
    assert state.particles.population.sum() == pytest.approx(1)
    assert loss.last_statistical_sink is sink
    np.testing.assert_array_equal(state.gas.concentration, gas)


@pytest.mark.parametrize(
    "array,reset", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize(
    "leaf",
    [
        "growth",
        "transfer",
        "source",
        "chemistry",
        "collision",
        "loss",
        "wall",
        "noop",
    ],
)
def test_split_leaf_preserves_caller_clock_precision(leaf, array, reset):
    """A copy hook or a wider start cannot retime an accepted interval."""

    class WideningClock(np.ndarray):
        def __deepcopy__(self, memo):
            return self.item()

    class Rebox(RunnableABC):
        def execute(self, aerosol, time_step, sub_steps=1):
            box = aerosol.particles.boxes[0]
            assert box.clock == 20.25
            self.boxes = aerosol.particles.boxes
            self.gas = aerosol.gas.concentration.copy()
            self.clock = np.float16(21.25 if reset else box.clock)
            if array:
                self.clock = np.array(self.clock).view(WideningClock)
            box.clock = self.clock
            return aerosol

    if leaf == "chemistry":
        state, resolved, columns = experiment("uptake")
        first = process = _fit(state, resolved, columns)
    else:
        state, source, first = _case(True, transfer=leaf == "transfer")
        process = {
            "growth": first,
            "transfer": first,
            "source": source,
            "collision": _process(),
            "loss": Dilution(DilutionStrategy(1)),
            "wall": WallLoss(_wall_strategies()[0]),
            "noop": Dilution(DilutionStrategy(0)),
        }[leaf]
    state.particles.boxes[0].clock = 20.249
    rebox = Rebox()
    sequence = first | rebox | process
    if reset:
        with pytest.raises(ValueError, match="clock cannot advance"):
            sequence.execute(state, 0.001)
        assert state.particles.boxes is rebox.boxes
        assert rebox.boxes[0].clock is rebox.clock
        np.testing.assert_array_equal(state.gas.concentration, rebox.gas)
        return

    sequence.execute(state, 0.001)
    boxes = state.particles.boxes
    clock = boxes[0].clock
    assert isinstance(clock, np.ndarray if array else np.float16)
    assert clock.dtype == np.float16 and clock == 20.25
    assert not np.shares_memory(clock, rebox.clock)
    gas = state.gas.concentration.copy()
    with pytest.raises(ValueError, match="clock cannot advance"):
        (process | first).execute(state, 0.001)
    assert state.particles.boxes is boxes
    np.testing.assert_array_equal(state.gas.concentration, gas)


@pytest.mark.parametrize(
    "start,dt", [(np.float16(20.25), 0.001), (float(2**53), 1.0)]
)
def test_repeated_stalled_growth_cannot_debit_gas(start, dt):
    """Repeated failed transfers leave the whole multibox state untouched."""
    state, growth, _ = _two_boxes()
    boxes = state.particles.boxes
    boxes[0].clock = start
    gas = state.gas.concentration.copy()
    mass = state.particles.species_mass_inventory
    loss = Dilution(DilutionStrategy(0.1))
    for _ in range(2):
        with pytest.raises(
            ValueError, match="condensation clock cannot advance"
        ):
            (growth | loss).execute(state, dt)
        assert state.particles.boxes is boxes
        assert [box.clock for box in boxes] == [start, 7]
        assert loss.last_statistical_sink is None
        np.testing.assert_array_equal(state.gas.concentration, gas)
        np.testing.assert_array_equal(
            state.particles.species_mass_inventory, mass
        )
    boxes[0].clock = 20.0
    (growth | loss).execute(state, dt)
    assert boxes is not state.particles.boxes
    assert state.particles.boxes[0].clock == 20 + dt
    assert state.gas.concentration[0, 2] < gas[0, 2] * np.exp(-0.1 * dt)


@pytest.mark.parametrize(
    "kind", [CondensationIsothermalStaggered, CondensationLatentHeat]
)
def test_stalled_reset_keeps_prior_growth_diagnostics_and_rng(kind):
    """A reset after accepted growth must reject before another publication."""
    growth, state, _ = _make_case(kind)
    context = CPUExecutionContext(42, ("parcel",))

    class Reset(RunnableABC):
        def execute(self, aerosol, time_step, sub_steps=1, **kwargs):
            self.boxes = aerosol.particles.boxes
            self.boxes[0].clock = np.array(20.25, dtype=np.float16)
            self.gas = aerosol.gas.concentration.copy()
            self.rng = context._checkpoint()
            self.energy = getattr(growth, "last_latent_heat_energy", None)
            return aerosol

    reset = Reset()
    with pytest.raises(ValueError, match="condensation clock cannot advance"):
        (growth | reset | growth).execute(state, 0.001, context=context)
    assert state.particles.boxes is reset.boxes
    assert reset.boxes[0].clock == 20.25
    np.testing.assert_array_equal(state.gas.concentration, reset.gas)
    np.testing.assert_equal(context._checkpoint(), reset.rng)
    assert getattr(growth, "last_latent_heat_energy", None) is reset.energy


@pytest.mark.parametrize("shared_copy", [False, True])
def test_detached_array_clock_cannot_change_shared_start(shared_copy):
    """Editing the prior input after growth must not retime nucleation."""

    class SharedClock(np.ndarray):
        def __copy__(self):
            return self

    state, growth, source = _two_boxes()
    original = np.array(20.0)
    if shared_copy:
        original = original.view(SharedClock)
    state.particles.boxes[0].clock = original

    class EditDetached(RunnableABC):
        def execute(self, aerosol, time_step, sub_steps=1):
            original[...] = 40.0
            assert aerosol.particles.boxes[0].clock == 21
            return aerosol

    (growth | EditDetached() | source).execute(state, 1)
    assert original == 40
    assert [box.clock for box in state.particles.boxes] == [21, 8]


@pytest.mark.parametrize("array", [False, True])
@pytest.mark.parametrize(
    "start, duration, reset",
    [
        (20.0, 0.1, np.float16(20.09375)),
        (20.0, 0.1, np.float32(20.1)),
        (20.0, 0.1, np.nextafter(np.longdouble(20.1), np.longdouble(21))),
        (float(2**53 - 2), 2.0, np.int64(2**53 + 1)),
        (float(2**53 - 2), 2.0, np.uint64(2**53 + 1)),
    ],
)
def test_clock_reset_retains_numeric_precision(start, duration, reset, array):
    """A nearby reset starts a new interval even if promotion hides it."""
    state, growth, _ = _two_boxes()
    state.particles.boxes[0].clock = start

    class Reset(RunnableABC):
        def execute(self, aerosol, time_step, sub_steps=1):
            aerosol.particles.boxes[0].clock = (
                np.array(reset) if array else reset
            )
            return aerosol

    (growth | Reset() | growth).execute(state, duration)
    # Advance in the reset clock's own precision. The other box continues.
    first, second = state.particles.boxes
    assert (
        first.clock.as_integer_ratio() == (reset + duration).as_integer_ratio()
    )
    assert second.clock == 7.0 + duration


@pytest.mark.parametrize("reject", [False, True])
def test_pressure_callback_sees_committed_growth(reject):
    """A clock-dependent vapor law must see the same state as an observer."""
    state, source, growth = _case(True)
    particles, gas, env = state.particles, state.gas, state.environment
    particles.boxes[0].clock = 20.0
    observations = []

    class Boundary(RunnableABC):
        def execute(self, aerosol, time_step, sub_steps=1):
            assert aerosol is state
            self.boxes = aerosol.particles.boxes
            self.gas = aerosol.gas.concentration.copy()
            self.ratios = aerosol.environment.saturation_ratio.copy()
            return aerosol

    class Pressure(ConstantVaporPressureStrategy):
        def pure_vapor_pressure(self, *args, **kwargs):
            boxes = state.particles.boxes
            clock = boxes[0].clock
            if hasattr(boundary, "boxes"):
                observations.append((clock, boxes))
                if reject:
                    raise ValueError("pressure callback failed")
            pressure = super().pure_vapor_pressure(*args, **kwargs)
            return pressure if clock >= 21 else pressure / 2

    boundary = Boundary()
    laws = growth.condensation_strategy.vapor_pressure_strategy
    laws[2] = Pressure(laws[2].pure_vapor_pressure(298.15))
    sequence = growth | boundary | source
    if reject:
        with pytest.raises(ValueError, match="pressure callback failed"):
            sequence.execute(state, 1)
        assert particles.boxes is boundary.boxes
        np.testing.assert_array_equal(gas.concentration, boundary.gas)
        np.testing.assert_array_equal(env.saturation_ratio, boundary.ratios)
        assert particles.population.sum() == 2
    else:
        assert sequence.execute(state, 1) is state
        # At 21 s, S=2 admits four births. At 20 s, S=4 would reject.
        assert particles.population.sum() == pytest.approx(6)
        assert env.saturation_ratio[0, 2] == pytest.approx(1.5)
        assert observations[-1][1] is particles.boxes
    assert observations[0][1] is boundary.boxes
    assert all(clock == 21 for clock, _ in observations)
    assert state.particles is particles
    assert state.gas is gas
    assert state.environment is env
    assert particles.boxes[0].clock == 21


def test_native_step_debits_original_gas_with_independent_copy():
    """A caller's copy policy cannot split the gas and particle commits."""

    class IndependentCopy(Aerosol):
        def __copy__(self):
            return deepcopy(self)

    original, source, growth = _case(True)
    state = IndependentCopy(
        particles=original.particles,
        gas=original.gas,
        environment=original.environment,
    )
    gas = state.gas.concentration
    ratios = state.environment.saturation_ratio
    initial = gas[0, 2]
    assert (growth | source).execute(state, 1) is state
    assert state.particles is original.particles
    assert state.gas.concentration is gas
    assert state.environment.saturation_ratio is ratios
    assert state.particles.population.sum() == pytest.approx(6)
    # Four births in 0.25 m³ remove 16 of the original 64 molecules/m³.
    assert gas[0, 2] / initial == pytest.approx(0.75)
    assert ratios[0, 2] == pytest.approx(1.5)
    assert state.particles.boxes[0].clock == 1


@pytest.mark.parametrize("kind", ["getter", "particles", "box"])
def test_rejected_source_keeps_subclass_inputs(kind):
    """Neither cached accessors nor shared copies may expose staged clocks."""

    class CachedParticles(Aerosol):
        def _bind_data(self, particles, gas, environment):
            super()._bind_data(particles, gas, environment)
            self.cached = particles

        @property
        def particles(self):
            return self.cached

        @particles.setter
        def particles(self, particles):
            self._replace_data(
                particles=particles, gas=self.gas, environment=self.environment
            )

    class SharedParticles(StatisticalParticleData):
        def __copy__(self):
            return self

    class SharedBox(StatisticalParticleBox):
        def __copy__(self):
            return self

    class Boundary(RunnableABC):
        def execute(self, aerosol, time_step, sub_steps=1):
            particles = aerosol.particles
            if kind == "box":
                particles.boxes = (SharedBox(**vars(particles.boxes[0])),)
            self.boxes = particles.boxes
            return aerosol

    state, source, growth = _case(True)
    if kind == "getter":
        state = CachedParticles(
            particles=state.particles,
            gas=state.gas,
            environment=state.environment,
        )
    elif kind == "particles":
        state.particles = SharedParticles(**vars(state.particles))
    particles = state.particles
    particles.boxes[0].clock = 20.0
    state.gas.concentration[0, 2] *= 2
    gas = state.gas.concentration.copy()
    boundary = Boundary()
    with pytest.raises(ValueError, match="saturation outside validity domain"):
        (growth | boundary | source).execute(state, 1)
    assert state.particles is particles
    assert particles.boxes is boundary.boxes
    assert particles.boxes[0].clock == 21
    np.testing.assert_array_equal(state.gas.concentration, gas)


def test_staging_preserves_caller_validation_and_single_publication():
    """Validate the supplied population and publish each accepted tuple once."""

    class CheckedParticles(StatisticalParticleData):
        commits = 0

        def __setattr__(self, name, value):
            if name == "boxes" and hasattr(self, "boxes"):
                self.commits += 1
            super().__setattr__(name, value)

        def validate_representation(self):
            super().validate_representation()
            if self.commits:
                raise ValueError("population requires inspection")

    state, source, growth = _case(True)
    state.particles = CheckedParticles(**vars(state.particles))
    initial = state.gas.concentration.copy()
    with pytest.raises(ValueError, match="population requires inspection"):
        (growth | source).execute(state, 1)
    assert state.particles.commits == 1
    assert state.particles.boxes[0].clock == 1
    np.testing.assert_array_equal(state.gas.concentration, initial)


def test_shared_layout_template_cannot_rewind_accepted_boxes():
    """A defective native copy must fail before staging a clock on the caller."""

    class SharedTemplate(StatisticalParticleData):
        def copy(self):
            return self

    class Boundary(RunnableABC):
        def execute(self, aerosol, time_step, sub_steps=1):
            aerosol.particles = SharedTemplate(**vars(aerosol.particles))
            self.boxes = aerosol.particles.boxes
            return aerosol

    state, source, growth = _case(True)
    state.particles.boxes[0].clock = 20.0
    gas = state.gas.concentration.copy()
    boundary = Boundary()
    with pytest.raises(ValueError, match="independent boxes"):
        (growth | boundary | source).execute(state, 1)
    assert state.particles.boxes is boundary.boxes
    assert state.particles.boxes[0].clock == 21
    np.testing.assert_array_equal(state.gas.concentration, gas)


@pytest.mark.parametrize("level", ["population", "box"])
@pytest.mark.parametrize("limit", [3, 6])
def test_source_validates_proposed_population_before_commit(level, limit):
    """The four proposed births must pass the caller's native validators."""
    proposals = []

    def check(count, clock):
        if count > 2:
            proposals.append((count, clock))
        if count > limit:
            raise ValueError("population limit exceeded")

    class LimitedParticles(StatisticalParticleData):
        def validate_representation(self):
            super().validate_representation()
            check(self.population.sum(), self.boxes[0].clock)

    class LimitedBox(StatisticalParticleBox):
        def validate(self, species, capacity, buffer):
            super().validate(species, capacity, buffer)
            count = self.weight[self.packet["row"]] @ self.packet["count"]
            check(count, self.clock)

    class Boundary(RunnableABC):
        def execute(self, aerosol, time_step, sub_steps=1):
            particles = aerosol.particles
            if level == "box":
                particles.boxes = (LimitedBox(**vars(particles.boxes[0])),)
            self.boxes = particles.boxes
            return aerosol

    state, source, growth = _case(True)
    if level == "population":
        state.particles = LimitedParticles(**vars(state.particles))
    particles = state.particles
    particles.boxes[0].clock = 20.0
    gas = state.gas.concentration.copy()
    ratios = state.environment.saturation_ratio.copy()
    boundary = Boundary()
    sequence = growth | boundary | source
    if limit == 3:
        with pytest.raises(ValueError, match="population limit exceeded"):
            sequence.execute(state, 1)
        assert particles.boxes is boundary.boxes
        assert particles.population.sum() == 2
        np.testing.assert_array_equal(state.gas.concentration, gas)
        np.testing.assert_array_equal(
            state.environment.saturation_ratio, ratios
        )
    else:
        sequence.execute(state, 1)
        assert particles.population.sum() == 6
        assert state.gas.concentration[0, 2] / gas[0, 2] == pytest.approx(0.75)
        assert state.environment.saturation_ratio[0, 2] == pytest.approx(1.5)
    assert proposals == [(6, 21)]
    assert state.particles is particles
    assert particles.boxes[0].clock == 21


@pytest.mark.parametrize("leaf", ["source", "loss", "wall", "collision"])
def test_validators_keep_committed_clock_floor(leaf):
    """Both the input and proposed output are valid at the growth boundary."""

    class Limited(StatisticalParticleData):
        floor = 0.0

        def validate_representation(self):
            super().validate_representation()
            if self.boxes[0].clock < self.floor:
                raise ValueError("clock precedes accepted state")

    class Boundary(RunnableABC):
        def execute(self, aerosol, time_step, sub_steps=1):
            particles = aerosol.particles
            particles.floor = particles.boxes[0].clock
            particles.validate_representation()
            return aerosol

    state, source, growth = _case(True)
    state.particles = Limited(**vars(state.particles))
    state.particles.boxes[0].clock = 20.0
    initial = state.gas.concentration[0, 2]
    process = {
        "source": source,
        "loss": Dilution(DilutionStrategy(0.1)),
        "wall": WallLoss(_wall_strategies()[0]),
        "collision": _process(),
    }[leaf]
    (growth | Boundary() | process).execute(state, 1)
    assert state.particles.floor == state.particles.boxes[0].clock == 21
    if leaf == "source":
        assert state.particles.population.sum() == 6
        assert state.gas.concentration[0, 2] / initial == pytest.approx(0.75)
        assert state.environment.saturation_ratio[0, 2] == pytest.approx(1.5)


class _Increasing(StatisticalParticleData):
    """Require a strictly increasing clock on each publication."""

    store_first = False

    def __setattr__(self, name, value):
        if name == "boxes" and hasattr(self, "boxes"):
            if value[0].clock <= self.boxes[0].clock:
                if self.store_first:
                    super().__setattr__(name, value)
                raise ValueError("replacement must advance time")
        super().__setattr__(name, value)


@pytest.mark.parametrize("leaf", ["source", "loss"])
@pytest.mark.parametrize("store_first", [False, True])
def test_publication_rejection_retains_accepted_inventory(leaf, store_first):
    """A rejected equal-time assignment cannot publish a gas debit or ledger."""

    class Boundary(RunnableABC):
        def execute(self, aerosol, time_step, sub_steps=1):
            self.boxes = aerosol.particles.boxes
            return aerosol

    state, source, growth = _case(True)
    state.particles = _Increasing(**vars(state.particles))
    state.particles.store_first = store_first
    state.particles.boxes[0].clock = 20.0
    state.environment.saturation_ratio[0, 2] = 1.25
    gas = state.gas.concentration.copy()
    ratios = state.environment.saturation_ratio.copy()
    loss = Dilution(DilutionStrategy(np.log(2)))
    boundary = Boundary()
    process = source if leaf == "source" else loss
    with pytest.raises(ValueError, match="replacement must advance time"):
        (growth | boundary | process).execute(state, 1)
    assert state.particles.boxes is boundary.boxes
    assert state.particles.boxes[0].clock == 21
    assert state.particles.population.sum() == 2
    np.testing.assert_array_equal(state.gas.concentration, gas)
    np.testing.assert_array_equal(state.environment.saturation_ratio, ratios)
    assert source.last_statistical_source is None
    assert loss.last_statistical_sink is None


@pytest.mark.parametrize("storage", ["boxes", "_published", "_slot"])
@pytest.mark.parametrize("leaf", ["source", "loss"])
def test_rejected_property_is_not_called_again_during_rollback(storage, leaf):
    """A failed publication keeps its original exception and accepted tuple."""
    rejection = ValueError("rejected publication")
    attempts = []

    class Guard(StatisticalParticleData):
        __slots__ = ("_slot",)

        @property
        def boxes(self):
            if storage == "_slot":
                return self._slot
            return vars(self)[storage]

        @boxes.setter
        def boxes(self, value):
            reject = self is state.particles and boundary.accepted is not None
            if reject:
                attempts.append(value)
                if value is boundary.accepted:
                    raise RuntimeError("rollback invoked publication")
            if storage == "_slot":
                self._slot = value
            else:
                vars(self)[storage] = value
            if reject:
                raise rejection

    class Boundary(RunnableABC):
        accepted = None

        def execute(self, aerosol, time_step, sub_steps=1):
            self.accepted = aerosol.particles.boxes
            return aerosol

    state, source, growth = _case(True)
    boundary = Boundary()
    state.particles = Guard(**vars(state.particles))
    state.particles.boxes[0].clock = 20.0
    state.environment.saturation_ratio[0, 2] = 1.25
    gas = state.gas.concentration.copy()
    ratios = state.environment.saturation_ratio.copy()
    loss = Dilution(DilutionStrategy(np.log(2)))
    process = source if leaf == "source" else loss
    with pytest.raises(ValueError) as caught:
        (growth | boundary | process).execute(state, 1)
    assert caught.value is rejection
    assert len(attempts) == 1
    assert state.particles.boxes is boundary.accepted
    assert state.particles.boxes[0].clock == 21
    assert state.particles.population.sum() == 2
    np.testing.assert_array_equal(state.gas.concentration, gas)
    np.testing.assert_array_equal(state.environment.saturation_ratio, ratios)
    assert source.last_statistical_source is None
    assert loss.last_statistical_sink is None


@pytest.mark.parametrize("leaf", ["source", "loss"])
@pytest.mark.parametrize("fail_after_restore", [False, True])
def test_indirect_box_storage_restores_accepted_tuple(leaf, fail_after_restore):
    """A property storing boxes in a dictionary can restore the old tuple."""
    rejection = ValueError("population must remain two")
    restore_error = RuntimeError("restored") if fail_after_restore else None
    accepted = None

    class Guard(StatisticalParticleData):
        @property
        def boxes(self):
            return self._storage["boxes"]

        @boxes.setter
        def boxes(self, value):
            vars(self).setdefault("_storage", {})["boxes"] = value
            if self is state.particles and accepted is not None:
                if self.population.sum() != 2:
                    raise rejection
                if restore_error is not None:
                    raise restore_error

    class Boundary(RunnableABC):
        def execute(self, aerosol, time_step, sub_steps=1):
            nonlocal accepted
            accepted = aerosol.particles.boxes
            return aerosol

    state, source, growth = _case(True)
    state.particles = Guard(**vars(state.particles))
    state.particles.boxes[0].clock = 20.0
    state.environment.saturation_ratio[0, 2] = 1.25
    gas = state.gas.concentration.copy()
    ratios = state.environment.saturation_ratio.copy()
    loss = Dilution(DilutionStrategy(np.log(2)))
    process = source if leaf == "source" else loss
    with pytest.raises(ValueError) as caught:
        (growth | Boundary() | process).execute(state, 1)
    assert caught.value is rejection
    assert rejection.__cause__ is restore_error
    assert state.particles.boxes is accepted
    assert state.particles.boxes[0].clock == 21
    assert state.particles.population.sum() == 2
    np.testing.assert_array_equal(state.gas.concentration, gas)
    np.testing.assert_array_equal(state.environment.saturation_ratio, ratios)
    assert source.last_statistical_source is None
    assert loss.last_statistical_sink is None


def test_malformed_gas_reaches_native_validation():
    """No gas snapshot or restore should run for a non-array destination."""
    state, _, _ = _case(True)
    state.particles = _Increasing(**vars(state.particles))
    boxes = state.particles.boxes
    gas = state.gas.concentration.tolist()
    state.gas.concentration = gas
    loss = Dilution(DilutionStrategy(0.1))
    for process in (loss, loss | loss):
        with pytest.raises(
            ValueError, match=r"gas\.concentration must be a rank-2 ndarray"
        ) as caught:
            process.execute(state, 1)
        assert caught.value.__cause__ is None
        assert state.gas.concentration is gas
        assert state.particles.boxes is boxes


@pytest.mark.parametrize("ids", [None, (), (0, 1)])
@pytest.mark.parametrize("after_growth", [False, True])
def test_invalid_box_ids_reach_native_validation(ids, after_growth):
    """Bad IDs reject the current leaf before clock lookup or publication."""

    class Invalidate(RunnableABC):
        def execute(self, aerosol, time_step, sub_steps=1):
            self.accepted = aerosol.particles.boxes
            aerosol.particles.box_ids = ids
            return aerosol

    state, _, growth = _case(True)
    particles = state.particles
    particles.boxes[0].clock = 20.0
    original_ids = particles.box_ids
    gas = state.gas.concentration.copy()
    loss = Dilution(DilutionStrategy(np.log(2)))
    invalidate = Invalidate()
    if after_growth:
        sequence = growth | invalidate | loss
    else:
        invalidate.execute(state, 1)
        sequence = loss | loss

    for process in (sequence, loss):
        with pytest.raises(
            ValueError, match="^box IDs must be distinct nonnegative integers$"
        ):
            process.execute(state, 1)
        assert particles.box_ids is ids
        assert particles.boxes is invalidate.accepted
        assert particles.boxes[0].clock == 20 + after_growth
        assert particles.population.sum() == 2
        assert loss.last_statistical_sink is None
        np.testing.assert_array_equal(state.gas.concentration, gas)

    # Once corrected, two half-loss steps share one new second.
    particles.box_ids = original_ids
    (loss | loss).execute(state, 1)
    assert particles.boxes[0].clock == 21 + after_growth
    assert particles.population.sum() == pytest.approx(0.5)
    np.testing.assert_allclose(state.gas.concentration, gas / 4, atol=0)


@pytest.mark.parametrize(
    "owner", ["context", "continued", "generator", "legacy"]
)
def test_rejected_staggered_growth_retains_random_continuation(owner):
    """Retry from the accepted prefix must reproduce a clean growth step."""
    growth, state, _ = _make_case(CondensationIsothermalStaggered)
    context = None
    if owner in ("context", "continued"):
        context = CPUExecutionContext(42, ("parcel",))
    else:
        growth.condensation_strategy.random_state = (
            np.random.default_rng(42)
            if owner == "generator"
            else np.random.RandomState(42)
        )
    supplied = growth.condensation_strategy.random_state
    view = (
        context.with_box_ids(context.box_ids) if context is not None else None
    )

    def continuation(process, streams):
        if streams is not None:
            return streams._checkpoint()
        rng = process.condensation_strategy.random_state
        if isinstance(rng, np.random.Generator):
            return rng.bit_generator.state
        return rng.get_state()

    observed = []

    class ObservePublication(_Increasing):
        def __setattr__(self, name, value):
            if name == "boxes" and self is state.particles:
                observed.append(continuation(growth, context))
            super().__setattr__(name, value)

    state.particles = ObservePublication(**vars(state.particles))

    class Boundary(RunnableABC):
        def execute(self, aerosol, time_step, sub_steps=1, **kwargs):
            self.boxes = aerosol.particles.boxes
            self.reference = deepcopy((aerosol, growth, context))
            return aerosol

    boundary = Boundary()
    first = growth if owner == "continued" else Dilution(DilutionStrategy(0))
    with pytest.raises(ValueError, match="replacement must advance time"):
        (first | boundary | growth).execute(state, 0.01, context=context)
    expected, control, streams = boundary.reference
    assert state.particles.boxes is boundary.boxes
    assert growth.condensation_strategy.random_state is supplied
    np.testing.assert_equal(observed[-1], continuation(control, streams))
    np.testing.assert_array_equal(
        state.gas.concentration, expected.gas.concentration
    )
    np.testing.assert_equal(
        continuation(growth, context), continuation(control, streams)
    )

    # Retry through the sequence and compare with one standalone step.
    (growth | Boundary()).execute(state, 0.01, context=context)
    control.execute(expected, 0.01, context=streams)
    assert growth.condensation_strategy.random_state is supplied
    np.testing.assert_equal(
        continuation(growth, view), continuation(control, streams)
    )
    np.testing.assert_array_equal(
        state.gas.concentration, expected.gas.concentration
    )
    np.testing.assert_array_equal(
        state.particles.species_mass_inventory,
        expected.particles.species_mass_inventory,
    )


@pytest.mark.parametrize("alias", ["shared", "cross", "swap"])
def test_template_copy_preserves_physical_box_ownership(alias):
    """Deepcopy may retain sharing. No template may reuse a caller box."""
    state, growth, _ = _two_boxes()
    if alias == "shared":
        state.particles.boxes[1].clock = 19.0

    class CopyParticles(StatisticalParticleData):
        def copy(self):
            result = deepcopy(self)
            if alias == "cross":
                result.boxes = (self.boxes[1], self.boxes[1])
            if alias == "swap":
                result.boxes = (result.boxes[0], self.boxes[0])
            return result

    class Boundary(RunnableABC):
        def execute(self, aerosol, time_step, sub_steps=1):
            particles = CopyParticles(**vars(aerosol.particles))
            if alias == "shared":
                particles.boxes = (particles.boxes[0],) * 2
            aerosol.particles = particles
            self.boxes = particles.boxes
            self.gas = aerosol.gas.concentration.copy()
            return aerosol

    boundary = Boundary()
    sequence = growth | boundary | growth
    if alias == "shared":
        sequence.execute(state, 1)
        assert [b.clock for b in state.particles.boxes] == [21, 22]
        assert [b.clock for b in boundary.boxes] == [21, 21]
    else:
        with pytest.raises(ValueError, match="independent boxes"):
            sequence.execute(state, 1)
        assert state.particles.boxes is boundary.boxes
        assert [b.clock for b in boundary.boxes] == [21, 8]
        np.testing.assert_array_equal(state.gas.concentration, boundary.gas)


def test_shared_chemistry_template_has_independent_clock_starts():
    """Only the first ID continues its interval after duplicating its box."""
    state, resolved, columns = experiment("uptake")
    chemistry = _fit(state, resolved, columns)
    state.particles.boxes[0].clock = 20.0
    state.particles.boxes[1].clock = 7.0

    class SharedCopy(StatisticalParticleData):
        def copy(self):
            return deepcopy(self)

    class Duplicate(RunnableABC):
        def execute(self, aerosol, time_step, sub_steps=1):
            particles = SharedCopy(**vars(aerosol.particles))
            particles.boxes = (particles.boxes[0],) * 2
            aerosol.particles = particles
            return aerosol

    (chemistry | Duplicate() | chemistry).execute(state, 0.01)
    assert [b.clock for b in state.particles.boxes] == [20.01, 20.01 + 0.01]
