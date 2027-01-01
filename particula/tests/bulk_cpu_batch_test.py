"""Exercise direct bulk transactions with synthetic, test-only hooks."""

from copy import deepcopy

import numpy as np
import pytest
from particula import Aerosol, AerosolBuilder, FieldSpec, _cpu_batch, citations
from particula.aerosol_validation import validate_aerosol_structure
from particula.dynamics.dilution import DilutionStrategy
from particula.dynamics.particle_process import Dilution
from particula.equilibria import Equilibria
from particula.execution import CPUExecutionContext
from particula.execution.cpu_simulation import CPUSimulation
from particula.execution.recording import Recorder
from particula.extension_fields import ExtensionFields, field_dimensions
from particula.gas import EnvironmentData, GasData
from particula.particles.bulk_particle_data import BulkLayout, BulkParticleData
from particula.runnable import RunnableABC
from particula.tests.cpu_batch_test import state as ordinary_state

_CLOUD = ("mass", "cloud")
_RAIN = ("mass", "rain")
_PROFILES = ("kessler1969", "sb2001")


def _state(profile="kessler1969"):
    layout = BulkLayout.for_profile(profile)
    values = {_CLOUD: np.array([0.125, 0.5]), _RAIN: np.array([0.25, 0.125])}
    if profile == "sb2001":
        values["number", "cloud"] = np.array([8.0, 16.0])
        values["number", "rain"] = np.array([1.0, 2.0])
    return Aerosol(
        particles=BulkParticleData(
            layout, np.array([0.5, 2.0]), np.array([0.25, 3.0]), values
        ),
        gas=GasData(
            ["inert", "water"],
            np.array([0.028, 0.018]),
            np.array([[1.0, 0.01], [2.0, 0.02]]),
            np.array([False, True]),
        ),
        environment=EnvironmentData(
            [280, 300], [101325, 90000], [[0, 1], [0, 0.5]]
        ),
    )


class _Transfer(RunnableABC):
    """Move an exactly representable fraction between two positive fields."""

    _namespace = "test.transfer"

    def __init__(self, layout, fault=None):
        self._bulk_layout = layout
        self.fault = fault

    def _writer_fields(self, aerosol):
        return (
            "particles.values.mass.cloud",
            "particles.values.mass.rain",
            *aerosol.fields.specs,
        )

    def _rate_box(self, aerosol):
        value = aerosol.particles.values[_CLOUD][0] / 4
        return {"cloud": -value, "rain": value}

    def _execute_box(self, aerosol, time_step, sub_steps=1):
        values = aerosol.particles.values
        moved = time_step * values[_CLOUD][0] / 4
        values[_CLOUD][0] -= moved
        values[_RAIN][0] += moved
        if aerosol.fields.specs:
            aerosol.fields["lab.age"][:] += time_step
            aerosol.fields["lab.delta"][0, 1] += moved
        if self.fault and aerosol.environment.temperature[0] == 300:
            self.fault(aerosol)
        return aerosol


class _StochasticTransfer(_Transfer):
    """Exercise stream ownership with one draw per box when available."""

    def _is_stochastic(self, aerosol):
        return True

    def _box_worker(self, box, boxes, transaction):
        if transaction is not None:
            transaction.generator(self._namespace, box).random()
        return super()._box_worker(box, boxes, transaction)


def _extensions(state):
    state.fields.add(FieldSpec("lab.age", ("box",), "s"))
    state.fields.add(FieldSpec("lab.delta", ("box", "gas_species"), "kg/kg"))


def _snapshot(state):
    return {k: v.copy() for k, v in _cpu_batch.arrays(state).items()}


def _unchanged(state, snapshot):
    actual = _cpu_batch.arrays(state)
    assert actual.keys() == snapshot.keys()
    for key, expected in snapshot.items():
        np.testing.assert_array_equal(actual[key], expected, err_msg=key)


@pytest.mark.parametrize("profile", _PROFILES)
def test_bulk_admission_and_replacement(profile):
    """Builder, direct and coordinated replacement preserve supplied objects."""
    state = _state(profile)
    p, g, e = state.particles, state.gas, state.environment
    assert field_dimensions(p, g) == {"box": 2, "gas_species": 2}
    built = (
        AerosolBuilder().set_particles(p).set_gas(g).set_environment(e).build()
    )
    assert built.particles is p and built.gas is g and built.environment is e
    replacement = p.copy()
    state.particles = replacement
    assert state.particles is replacement
    _extensions(state)
    fields = state.fields
    state.replace_data(particles=p, gas=g, environment=e)
    assert state.particles is p and state.fields is fields
    replacement.volume[1] = 0
    validate_aerosol_structure(replacement, g, e)
    with pytest.raises(ValueError, match="volume"):
        state.replace_data(particles=replacement, gas=g.copy(), environment=e)
    assert state.particles is p and state.gas is g
    replacement.values[_RAIN].resize((1, 2))
    with pytest.raises(ValueError, match="mass.rain"):
        validate_aerosol_structure(replacement, g, e)
    gas = g.copy()
    gas.name.reverse()
    with pytest.raises(ValueError, match="gas order"):
        state.gas = gas
    gas.concentration = gas.concentration[:1]
    with pytest.raises(ValueError, match="box count"):
        state.gas = gas
    assert state.gas is g and state.fields is fields


@pytest.mark.parametrize(
    "axes",
    [("particle",), ("particle_species",), ("particle", "particle_species")],
)
def test_bulk_rejects_particle_axes(axes):
    """Reject incompatible descriptors both at registration and at binding."""
    state = _state()
    spec = FieldSpec("lab.slot", ("box", *axes), "1")
    with pytest.raises(ValueError, match="axes"):
        state.fields.add(spec)
    assert not state.fields.specs
    fields = ExtensionFields(
        dict(box=2, gas_species=2, particle=2, particle_species=1)
    )
    fields.add(spec)
    with pytest.raises(ValueError, match="axes"):
        Aerosol(
            particles=state.particles,
            gas=state.gas,
            environment=state.environment,
            fields=fields,
        )


@pytest.mark.parametrize("profile", _PROFILES)
def test_bulk_deepcopy_snapshot(profile):
    """Detach all mutable state and retain the validated moment schema."""
    state = _state(profile)
    _extensions(state)
    before = _snapshot(state)
    clone, particles = deepcopy((state, state.particles))
    assert clone.particles is particles and particles is not state.particles
    assert particles.layout is state.particles.layout
    assert tuple(particles.values) == tuple(state.particles.values)
    with pytest.raises(TypeError):
        particles.values[_CLOUD] = np.ones(2)
    assert clone.gas.name is not state.gas.name
    assert clone.fields is not state.fields
    _unchanged(clone, before)
    original = _cpu_batch.arrays(state)
    for name, array in _cpu_batch.arrays(clone).items():
        assert not np.shares_memory(array, original[name])
    _Transfer(particles.layout).execute(clone, 1)
    particles.volume[0] *= 2
    particles.dry_air_mass[1] *= 2
    clone.gas.concentration[0, 0] = 3
    _unchanged(state, before)
    state.particles.volume[0] = 0
    with pytest.raises(ValueError, match="volume"):
        deepcopy(state)


@pytest.mark.parametrize("profile", _PROFILES)
def test_bulk_staging_and_geometry_writers(profile):
    """Views address only staged rows and publish into existing vectors."""
    state = _state(profile)
    _extensions(state)
    original = _cpu_batch.arrays(state)
    staged = _cpu_batch.detached(state)
    assert staged.gas.name == ["inert", "water"]
    assert staged.gas.name is not state.gas.name
    view = _cpu_batch.box_view(staged, 1)
    for name, array in _cpu_batch.arrays(view).items():
        assert np.shares_memory(array, _cpu_batch.arrays(staged)[name])
        assert not np.shares_memory(array, original[name])
    view.particles.volume[0] = 3
    view.particles.dry_air_mass[0] = 4
    np.testing.assert_array_equal(state.particles.volume, [0.5, 2])
    _cpu_batch.publish(
        state, staged, ("particles.volume", "particles.dry_air_mass")
    )
    np.testing.assert_array_equal(original["particles.volume"], [0.5, 3])
    np.testing.assert_array_equal(original["particles.dry_air_mass"], [0.25, 4])


@pytest.mark.parametrize("profile", _PROFILES)
@pytest.mark.parametrize("extensions", [False, True])
def test_bulk_execution_and_rates(profile, extensions):
    """Check independent rates, dry-air-weighted water and untouched lanes."""
    state = _state(profile)
    if extensions:
        _extensions(state)
    p = state.particles
    original = _cpu_batch.arrays(state)
    before = _snapshot(state)
    process = _Transfer(p.layout)
    with citations.collect() as run:
        rates = process.rate(state)
    assert not run.cite().snapshots()
    assert tuple(rates) == ("cloud", "rain")
    for value in rates.values():
        assert value.shape == (2,) and value.dtype == np.float64
    np.testing.assert_array_equal(rates["cloud"], [-0.03125, -0.125])
    np.testing.assert_array_equal(rates["rain"], [0.03125, 0.125])
    rates["cloud"][:] = 0
    process.execute(state, 0)
    _unchanged(state, before)
    assert process.execute(state, 1) is state
    assert state.particles is p
    for name, array in _cpu_batch.arrays(state).items():
        assert array is original[name]
        if name not in process._writer_fields(state):
            np.testing.assert_array_equal(array, before[name])
    np.testing.assert_array_equal(p.values[_CLOUD], [0.09375, 0.375])
    np.testing.assert_array_equal(p.values[_RAIN], [0.28125, 0.25])
    water = p.dry_air_mass * (p.values[_CLOUD] + p.values[_RAIN])
    np.testing.assert_array_equal(water, [0.09375, 1.875])
    if extensions:
        np.testing.assert_array_equal(state.fields["lab.age"], [1, 1])
        np.testing.assert_array_equal(
            state.fields["lab.delta"], [[0, 0.03125], [0, 0.125]]
        )


@pytest.mark.parametrize(
    "late",
    [
        {},
        None,
        {"rain": 1, "cloud": 2},
        {"cloud": 2},
        np.array([1]),
        {"cloud": np.array([1]), "rain": 2},
        {"cloud": np.array(1, dtype=object), "rain": 2},
        {"cloud": np.ma.masked, "rain": 2},
        {"cloud": np.inf, "rain": 2},
    ],
)
def test_invalid_rate_mapping(late):
    """A malformed second result cannot change state or create object arrays."""
    state = _state()
    before = _snapshot(state)
    process = _Transfer(state.particles.layout)
    results = iter([{"cloud": -1, "rain": 1}, late])
    process._rate_box = lambda _: next(results)
    with pytest.raises(ValueError, match="bulk rates"):
        process.rate(state)
    _unchanged(state, before)


@pytest.mark.skipif(
    np.finfo(np.longdouble).maxexp <= np.finfo(np.float64).maxexp,
    reason="longdouble has no wider exponent range on this platform",
)
def test_bulk_rate_overflow():
    """A finite second-box result must still fit the float64 output."""
    state = _state()
    before = _snapshot(state)
    process = _Transfer(state.particles.layout)
    values = iter([1, np.finfo(np.longdouble).max])
    process._rate_box = lambda _: {"cloud": next(values)}
    with pytest.raises(ValueError, match="float64 range"):
        process.rate(state)
    _unchanged(state, before)


def _fail(_):
    raise ValueError("late failure")


@pytest.mark.parametrize("profile", _PROFILES)
@pytest.mark.parametrize(
    "fault,match",
    [
        (_fail, "late failure"),
        (lambda s: s.particles.values[_CLOUD].fill(-1), "nonnegative"),
        (lambda s: s.gas.concentration.fill(0), "undeclared"),
        (lambda s: setattr(s, "gas", s.gas.copy()), "replaced"),
        (lambda s: s.gas.name.reverse(), "gas order"),
        (lambda s: s.gas.molar_mass.fill(1), "gas metadata"),
        (lambda s: s.gas.partitioning.fill(False), "gas metadata"),
    ],
)
def test_late_failure_discards_both_boxes(profile, fault, match):
    """Reject a bad second box before publishing moments or extensions."""
    state = _state(profile)
    _extensions(state)
    before = _snapshot(state)
    with pytest.raises(ValueError, match=match):
        _Transfer(state.particles.layout, fault).execute(state, 1)
    _unchanged(state, before)
    assert state.gas.name == ["inert", "water"]


def _relabel_and_write(view):
    view.gas.name = list(reversed(view.gas.name))
    view.gas.concentration[0, 0] = 42.0


@pytest.mark.parametrize("profile", _PROFILES)
def test_declared_gas_writer_cannot_relabel_second_box(profile):
    """A replacement list is local to the view, but gas writes go through."""

    class _GasWriter(_Transfer):
        def _writer_fields(self, aerosol):
            return (*super()._writer_fields(aerosol), "gas.concentration")

    state = _state(profile)
    _extensions(state)
    before = _snapshot(state)
    process = _GasWriter(state.particles.layout, _relabel_and_write)
    with pytest.raises(ValueError, match="gas order"):
        process.execute(state, 1)
    _unchanged(state, before)
    assert state.gas.name == ["inert", "water"]
    # The same declared update is legal when the labels stay aligned.
    process.fault = lambda s: s.gas.concentration[:, 0].fill(42)
    process.execute(state, 1)
    np.testing.assert_array_equal(
        state.gas.concentration, [[1, 0.01], [42, 0.02]]
    )


@pytest.mark.parametrize("profile", _PROFILES)
@pytest.mark.parametrize(
    "change", [_relabel_and_write, lambda s: s.gas.name.reverse()]
)
def test_rate_rejects_changed_gas_order(profile, change):
    """Reject a mislabeled tendency before returning detached columns."""
    state = _state(profile)
    before = _snapshot(state)
    process = _Transfer(state.particles.layout)

    def rate(view):
        if view.environment.temperature[0] == 300:
            change(view)
        return {"inert": view.gas.concentration[0, 0]}

    process._rate_box = rate
    with pytest.raises(ValueError, match="gas order"):
        process.rate(state)
    _unchanged(state, before)
    assert state.gas.name == ["inert", "water"]


def test_live_gas_order_snapshot_survives_explicit_rebinding():
    """A new valid binding cannot relabel rates from an earlier snapshot."""
    state = _state()
    # Retain the field store across replacement without pinning gas lanes.
    state.fields.add(FieldSpec("lab.age", ("box",), "s"))
    process = _Transfer(state.particles.layout)

    def rate(view):
        if view.environment.temperature[0] == 300:
            state.gas.name.reverse()
            state.gas = state.gas
        return {"inert": view.gas.concentration[0, 0]}

    process._rate_box = rate
    with pytest.raises(ValueError, match="gas order"):
        process.rate(state)


@pytest.mark.parametrize("profile", _PROFILES)
@pytest.mark.parametrize("nested", [False, True])
def test_missing_context_rejects_before_first_bulk_leaf(profile, nested):
    """A late stochastic leaf cannot leave an earlier transfer committed."""
    state = _state(profile)
    _extensions(state)
    before = _snapshot(state)
    layout = state.particles.layout
    first, last = _Transfer(layout), _StochasticTransfer(layout)
    sequence = first | ((first | last) if nested else last)
    with pytest.raises(ValueError, match="stochastic multi-box"):
        sequence.execute(state, 1)
    _unchanged(state, before)


def test_bulk_sequence_context_and_single_box_controls():
    """Preflight does not advance streams or require them for one box."""
    state = _state()
    _extensions(state)
    layout = state.particles.layout
    stochastic = _StochasticTransfer(layout)
    sequence = _Transfer(layout) | stochastic
    single = _cpu_batch.box_view(_cpu_batch.detached(state), 0)
    sequence.execute(single, 1)
    np.testing.assert_array_equal(single.fields["lab.age"], [2])
    context = CPUExecutionContext(17, ("a", "b"))
    expected = CPUExecutionContext(17, ("a", "b"))
    stochastic.execute(_state(), 1, context=expected)
    sequence.execute(state, 1, context=context)
    np.testing.assert_array_equal(state.fields["lab.age"], [2, 2])
    assert context._checkpoint() == expected._checkpoint()
    before = _snapshot(state)
    incompatible = _Transfer(BulkLayout.for_profile("sb2001"))
    with pytest.raises(ValueError, match="layout"):
        (stochastic | incompatible).execute(state, 1, context=context)
    assert context._checkpoint() == expected._checkpoint()
    _unchanged(state, before)


def test_bulk_sequence_preflight_and_commit_boundary():
    """Reject incompatible leaves early and retain successful earlier leaves."""
    state = _state("sb2001")
    first = _Transfer(state.particles.layout)
    before = _snapshot(state)
    wrong = _Transfer(BulkLayout.for_profile("kessler1969"))
    with pytest.raises(ValueError, match="layout"):
        (first | wrong).execute(state, 1)
    slot = Dilution(DilutionStrategy(0.1))
    with pytest.raises(NotImplementedError, match="bulk_moment"):
        (first | (first | slot)).execute(state, 1)
    _unchanged(state, before)
    ordinary = ordinary_state()
    initial = _snapshot(ordinary)
    with pytest.raises(ValueError, match="bulk_moment"):
        (slot | first).execute(ordinary, 1)
    _unchanged(ordinary, initial)
    bad = _Transfer(
        state.particles.layout, lambda s: s.particles.values[_RAIN].fill(0)
    )
    with pytest.raises(ValueError, match="mass/number"):
        (first | bad).execute(state, 1)
    np.testing.assert_array_equal(
        state.particles.values[_CLOUD], [0.09375, 0.375]
    )


@pytest.mark.parametrize("source", [ordinary_state, _state])
def test_direct_layout_check_precedes_writer_lookup(source):
    """Never ask a bulk writer to interpret incompatible storage."""
    state = source()
    before = _snapshot(state)
    process = _Transfer(BulkLayout.for_profile("sb2001"))
    process._writer_fields = lambda _: pytest.fail("unexpected writer lookup")
    with pytest.raises(
        ValueError, match="bulk_moment|incompatible bulk layout"
    ):
        process.execute(state, 1)
    _unchanged(state, before)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("concentration", np.nan),
        ("concentration", -1),
        ("molar_mass", np.inf),
        ("molar_mass", 0),
    ],
)
def test_invalid_bulk_gas_state(name, value):
    """Reject invalid gas inputs before publishing any transfer."""
    state = _state()
    getattr(state.gas, name).flat[-1] = value
    before = _snapshot(state)
    with pytest.raises(ValueError, match="invalid bulk gas state"):
        _Transfer(state.particles.layout).execute(state, 1)
    _unchanged(state, before)


@pytest.mark.parametrize(
    ("container", "name"),
    [
        ("gas", "concentration"),
        ("gas", "partitioning"),
        ("environment", "temperature"),
    ],
)
def test_bulk_rejects_wrong_dtype(container, name):
    """Staging cannot silently normalize incompatible live arrays."""
    state = _state()
    owner = getattr(state, container)
    setattr(owner, name, getattr(owner, name).astype(np.float32))
    before = _snapshot(state)
    with pytest.raises(ValueError, match=f"{name} requires"):
        _Transfer(state.particles.layout).execute(state, 1)
    _unchanged(state, before)


def test_bulk_rejects_stale_bindings_and_aliases():
    """Reject live state corruption and overlapping writers before copying."""
    state = _state()
    process = _Transfer(state.particles.layout)
    state.gas.name.reverse()
    with pytest.raises(ValueError, match="gas order"):
        process.rate(state)
    state.gas.name.reverse()
    state.environment.temperature = state.particles.values[_CLOUD]
    with pytest.raises(ValueError, match="alias"):
        process.execute(state, 1)
    state.environment.temperature = np.array([280.0, 300.0])
    state.particles.dry_air_mass[1] = np.nan
    with pytest.raises(ValueError, match="dry_air_mass"):
        process.execute(state, 1)


def test_bulk_excludes_unadapted_consumers():
    """No implicit admission to slot dynamics, persistent owners or histories."""
    state = _state()
    before = _snapshot(state)
    process = _Transfer(state.particles.layout)
    recorder = Recorder()
    slot = Dilution(DilutionStrategy(0.1))
    for operation in (
        lambda: Equilibria(object()).rate(state),
        lambda: Equilibria(object()).execute(state, 1),
        lambda: Dilution(object()).rate(state),
        lambda: Dilution(object()).execute(state, 1),
        lambda: slot.rate(state),
        lambda: slot.execute(state, 1),
        lambda: DilutionStrategy(0.1).step(state, 1),
        lambda: process.prepare(state, time_step=1),
        lambda: (process | process).prepare(state, time_step=1),
        lambda: CPUSimulation(state, process, time_step=1),
        lambda: recorder.record(0, state),
    ):
        with pytest.raises(NotImplementedError, match="bulk_moment"):
            operation()
    assert recorder.last_time is None
    _unchanged(state, before)


@pytest.mark.parametrize(
    "writers",
    [
        ("particles.volume", "particles.volume"),
        ("particles.population",),
        ("particles.values.number.cloud",),
        ("gas.molar_mass",),
        ("gas.partitioning",),
    ],
)
def test_invalid_second_writer_rejects_before_first_leaf(writers):
    """Preflight even a later leaf's writes against the actual layout."""
    state = _state()
    before = _snapshot(state)
    second = _Transfer(state.particles.layout)
    second._writer_fields = lambda _: writers
    with pytest.raises(ValueError, match="writer"):
        (_Transfer(state.particles.layout) | second).execute(state, 1)
    _unchanged(state, before)


def test_stale_live_destination_rejects_publication():
    """An explicitly replaced population cannot receive an old staged update."""
    state = _state()
    previous = state.particles
    replacement = previous.copy()
    replacement.values[_CLOUD][:] = 1
    process = _Transfer(
        previous.layout, lambda _: setattr(state, "particles", replacement)
    )
    with pytest.raises(ValueError, match="replaced"):
        process.execute(state, 1)
    assert state.particles is replacement
    np.testing.assert_array_equal(previous.values[_CLOUD], [0.125, 0.5])
    np.testing.assert_array_equal(replacement.values[_CLOUD], 1)


def test_copy_failure_restores_bulk_fields(monkeypatch):
    """Restore the partially written field as well as all preceding writes."""
    state = _state("sb2001")
    _extensions(state)
    before = _snapshot(state)
    copyto = np.copyto

    def fail(target, source):
        copyto(target, source)
        if target is state.fields["lab.age"]:
            raise RuntimeError("publication failed")

    monkeypatch.setattr(np, "copyto", fail)
    with pytest.raises(RuntimeError, match="publication failed"):
        _Transfer(state.particles.layout).execute(state, 1)
    _unchanged(state, before)


def test_rate_detaches_reused_mapping_and_retains_single_box_axis():
    """Copy each scalar before a shared buffer is overwritten by the next box."""
    state = _state()
    process = _Transfer(state.particles.layout)
    scratch = {"temperature": np.zeros(())}

    def rate(view):
        scratch["temperature"][...] = view.environment.temperature[0]
        return scratch

    process._rate_box = rate
    result = process.rate(state)
    one = process.rate(_cpu_batch.box_view(state, 1))
    scratch["temperature"][...] = 0
    np.testing.assert_array_equal(result["temperature"], [280, 300])
    np.testing.assert_array_equal(one["temperature"], [300])


def test_bulk_invalid_later_substep_preserves_previous_commit():
    """The second substep cannot undo earlier accepted changes."""
    state = _state()
    state.fields.add(FieldSpec("lab.age", ("box",), "s", maximum=1))
    process = _Transfer(state.particles.layout)

    def advance(view, time_step, sub_steps):
        view.fields["lab.age"][:] += time_step
        return view

    process._execute_box = advance
    with pytest.raises(ValueError, match="lab.age exceeds its maximum"):
        process.execute(state, 2, sub_steps=2)
    np.testing.assert_array_equal(state.fields["lab.age"], [1, 1])
