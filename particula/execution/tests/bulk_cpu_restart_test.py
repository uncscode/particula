"""Exact bulk CPU ownership with a test-only process and identity."""

from dataclasses import replace

import numpy as np
import pytest

from particula import Aerosol, FieldSpec, _cpu_batch
from particula.dynamics import Dilution
from particula.dynamics.dilution import DilutionStrategy
from particula.execution import cpu_simulation
from particula.execution.archive import read_archive, write_archive
from particula.execution.cpu_restart import (
    load_cpu_checkpoint,
    save_cpu_checkpoint,
)
from particula.execution.cpu_simulation import CPUSimulation
from particula.gas import EnvironmentData, GasData
from particula.particles.bulk_particle_data import BulkLayout, BulkParticleData
from particula.runnable import RunnableABC

_PROFILES = ("kessler1969", "sb2001")
_IDS = ("high", "low")


def _state(profile):
    layout = BulkLayout.for_profile(profile)
    values = {
        ("mass", "cloud"): np.array([0.125, 0.0]),
        ("mass", "rain"): np.array([0.0, 0.25]),
    }
    if profile == "sb2001":
        values["number", "cloud"] = np.array([16.0, 0.0])
        values["number", "rain"] = np.array([0.0, 4.0])
    state = Aerosol(
        particles=BulkParticleData(
            layout, np.array([0.5, 2.0]), np.array([0.4, 3.0]), values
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
    state.fields.add(FieldSpec("lab.age", ("box",), "s"))
    state.fields.add(FieldSpec("lab.draw", ("box", "gas_species"), "1"))
    return state


class _Probe(RunnableABC):
    """Exercise all mutable lanes and consume one draw per logical box."""

    _namespace = "test.bulk"

    def __init__(self, layout, factor=1):
        self._bulk_layout = layout
        self.factor = factor

    def _writer_fields(self, aerosol):
        return (
            "lab.age",
            "lab.draw",
            "gas.concentration",
            "environment.temperature",
            *(f"particles.values.{a}.{b}" for a, b in aerosol.particles.values),
        )

    def _is_stochastic(self, aerosol):
        return True

    def _box_worker(self, box, boxes, transaction):
        worker = super()._box_worker(box, boxes, transaction)
        worker.draw = transaction.generator(self._namespace, box).random()
        return worker

    def _execute_box(self, aerosol, time_step, sub_steps=1):
        for vector in aerosol.particles.values.values():
            vector[:] *= 1 + self.factor * self.draw * time_step
        aerosol.fields["lab.age"][:] += time_step
        aerosol.fields["lab.draw"][0, 1] = self.draw
        aerosol.gas.concentration[0, 1] += self.draw
        aerosol.environment.temperature[:] += self.factor * time_step
        return aerosol


@pytest.fixture
def admitted(monkeypatch):
    """Admit only the exact test leaf without changing native allowlists."""
    original = cpu_simulation.cpu_process_identity

    def identity(process, *, particles):
        if type(process) is _Probe and type(particles) is BulkParticleData:
            layout = process._bulk_layout
            return (
                process._namespace,
                layout.profile_id,
                layout.schema_version,
                process.factor,
            )
        return original(process, particles=particles)

    monkeypatch.setattr(cpu_simulation, "cpu_process_identity", identity)


def _same_state(left, right):
    assert left.particles.layout == right.particles.layout
    assert tuple(left.particles.values) == tuple(right.particles.values)
    assert left.gas.name == right.gas.name
    assert tuple(left.fields.specs.items()) == tuple(right.fields.specs.items())
    a, b = _cpu_batch.arrays(left), _cpu_batch.arrays(right)
    assert tuple(a) == tuple(b)
    for name in a:
        np.testing.assert_array_equal(
            a[name], b[name], strict=True, err_msg=name
        )
        assert not np.shares_memory(a[name], b[name])


def _same_owner(left, right):
    _same_state(left.snapshot(), right.snapshot())
    a, b = left.checkpoint(), right.checkpoint()
    assert replace(a, state=()) == replace(b, state=())


@pytest.mark.parametrize("profile", _PROFILES)
def test_owner_and_continuation(tmp_path, admitted, profile):
    """Match every accepted boundary, including a shortened last cycle."""
    state = _state(profile)
    layout = state.particles.layout
    process = _Probe(layout)
    owner = CPUSimulation(
        state, process, time_step=0.5, time=2, root_seed=71, box_ids=_IDS
    )
    _same_state(state, owner.snapshot())
    state.particles.volume[:] = 7
    state.gas.name.reverse()
    process.factor = 100
    snapshot = owner.snapshot()
    for vector in _cpu_batch.arrays(snapshot).values():
        vector[:] = 0
    _same_state(owner.snapshot(), _state(profile))
    initial = owner.checkpoint()
    for bound in (2.5, 3):
        owner.step(bound)
    accepted = owner.snapshot()
    np.testing.assert_array_equal(accepted.environment.temperature, [281, 301])
    np.testing.assert_array_equal(accepted.fields["lab.age"], [1, 1])
    assert accepted.particles.values["mass", "rain"][0] == 0
    assert accepted.particles.values["mass", "rain"][1] > 0.25
    assert accepted.particles.values["mass", "cloud"][0] > 0.125
    assert accepted.particles.values["mass", "cloud"][1] == 0
    saved = owner.checkpoint()
    assert saved.schema_version == 4
    assert saved.rng != initial.rng
    assert (saved.root_seed, saved.box_ids) == (71, _IDS)
    assert (saved.time, saved.time_step, saved.completed_steps) == (3, 0.5, 2)
    path = tmp_path / "bulk.pcr"
    save_cpu_checkpoint(saved, path)
    loaded = load_cpu_checkpoint(path)
    memory = CPUSimulation.resume(saved, _Probe(layout))
    disk = CPUSimulation.resume(loaded, _Probe(layout))
    for record in (saved, loaded):
        moments, gas, env, fields, _ = record.state
        moments.volume[:] = 0
        moments.dry_air_mass[:] = 0
        moments.values[0][:] = 0
        gas.name.reverse()
        gas.concentration[:] = 0
        env.temperature[:] = 0
        fields[0][1][:] = 0
    _same_state(accepted, owner.snapshot())
    for stop in (3, 3.5, 4, 4.5, 4.625):
        for run in (owner, memory, disk):
            assert run.step(stop) == stop
        _same_owner(owner, memory)
        _same_owner(owner, disk)


@pytest.mark.parametrize("profile", _PROFILES)
@pytest.mark.parametrize("leaf", [1, 2])
def test_failed_cycle_retains_last_acceptance(
    admitted, monkeypatch, profile, leaf
):
    """Discard even an earlier leaf's published writes, diagnostics and RNG."""
    state = _state(profile)
    layout = state.particles.layout
    process = _Probe(layout) | _Probe(layout, 2)
    owner = CPUSimulation(state, process, time_step=1, capture_citations=True)
    owner.step(1)
    before = owner.checkpoint()
    reference = CPUSimulation.resume(before, process)
    original = _Probe._execute_box
    visits = []

    def fail(self, aerosol, time_step, sub_steps=1):
        result = original(self, aerosol, time_step)
        visits.append(self.factor)
        if self.factor == leaf and aerosol.particles.volume[0] == 2:
            raise RuntimeError("late box")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(_Probe, "_execute_box", fail)
        with pytest.raises(RuntimeError, match="late box"):
            owner.step(2)
    assert visits == [1, 1, 2, 2][: 2 * leaf]
    _same_owner(owner, reference)
    owner.step(2)
    reference.step(2)
    _same_owner(owner, reference)


def test_no_implicit_bulk_identity():
    """Even a layout-aware runnable needs an explicit production identity."""
    state = _state("sb2001")
    with pytest.raises(NotImplementedError, match="bulk_moment"):
        CPUSimulation(state, _Probe(state.particles.layout), time_step=1)
    _same_state(state, _state("sb2001"))


def test_reject_mixed_or_changed_processes(admitted):
    """Reject incompatible leaves and differently configured resumptions."""
    state = _state("kessler1969")
    layout = state.particles.layout
    first, second = _Probe(layout), _Probe(layout, 2)
    foreign = _Probe(BulkLayout.for_profile("sb2001"))
    with pytest.raises(NotImplementedError, match="bulk_moment"):
        CPUSimulation(
            state, first | Dilution(DilutionStrategy(0.1)), time_step=1
        )
    with pytest.raises(ValueError, match="layout"):
        CPUSimulation(state, first | foreign, time_step=1)
    _same_state(state, _state("kessler1969"))
    saved = CPUSimulation(state, first | second, time_step=1).checkpoint()
    for process in (first, second | first, first | _Probe(layout, 3)):
        with pytest.raises(ValueError, match="configuration"):
            CPUSimulation.resume(saved, process)
    with pytest.raises(ValueError, match="layout"):
        CPUSimulation.resume(saved, foreign)
    with pytest.raises(ValueError, match="metadata"):
        CPUSimulation.resume(replace(saved, box_ids=_IDS), first | second)
    with pytest.raises(ValueError, match="schema"):
        CPUSimulation.resume(replace(saved, schema_version=2), first | second)


@pytest.mark.parametrize("profile", _PROFILES)
def test_malformed_vectors(admitted, profile, tmp_path):
    """Check the entire tuple before constructing a mapping or replacing disk."""
    state = _state(profile)
    process = _Probe(state.particles.layout)
    saved = CPUSimulation(state, process, time_step=1).checkpoint()
    moments, *rest = saved.state
    values = moments.values
    path = tmp_path / "bulk.pcr"
    save_cpu_checkpoint(saved, path)
    for bad in (
        values[:-1],
        values + values[:1],
        values[::-1],
        (values[1], *values[1:]),
        (values[0][:1], *values[1:]),
        (values[0].astype(np.float32), *values[1:]),
        (values[0][:, None], *values[1:]),
        (None, *values[1:]),
    ):
        broken = replace(saved, state=(replace(moments, values=bad), *rest))
        with pytest.raises(ValueError, match="bulk"):
            CPUSimulation.resume(broken, process)
        with pytest.raises(ValueError, match="bulk"):
            save_cpu_checkpoint(broken, path)
    _same_state(
        state,
        CPUSimulation.resume(load_cpu_checkpoint(path), process).snapshot(),
    )


def test_reject_corrupt_archive(admitted, tmp_path):
    """Reject malformed typed records even with intact numeric members."""
    state = _state("sb2001")
    saved = CPUSimulation(
        state, _Probe(state.particles.layout), time_step=1
    ).checkpoint()
    path = tmp_path / "valid.pcr"
    broken = tmp_path / "broken.pcr"
    save_cpu_checkpoint(saved, path)
    for edit in (
        "version",
        "keys",
        "unknown",
        "swap",
        "extra",
        "missing",
        "orphan",
        "relabel",
        "field",
    ):
        meta, arrays, blobs = read_archive(path, kind="restart")
        state = meta["checkpoint"]["fields"]["state"]["items"]
        record = state[0]
        layout = record["fields"]["layout"]["fields"]
        values = record["fields"]["values"]["items"]
        if edit == "version":
            layout["schema_version"] = True
        elif edit == "keys":
            layout["fields"]["items"].reverse()
        elif edit == "unknown":
            record["record"] = "UnknownMoments"
        elif edit == "swap":
            values[0], values[1] = values[1], values[0]
        elif edit == "extra":
            values.append(values[0])
        elif edit == "orphan":
            arrays["unused"] = np.zeros(2)
        elif edit == "relabel":
            meta["checkpoint"]["fields"]["schema_version"] = 2
        elif edit == "field":
            state[3]["items"][0]["items"][1] = None
        else:
            values.pop()
        write_archive(
            broken, kind="restart", metadata=meta, arrays=arrays, blobs=blobs
        )
        with pytest.raises(ValueError):
            load_cpu_checkpoint(broken)
