"""Bounded gas capacity controls without hardware speed assertions."""

from dataclasses import replace

import numpy as np
import pytest
from particula.dynamics.chemistry.process import GasChemistry
from scripts import chemistry_capacity as capacity
from scripts.assess_gas_chemistry import observe
from scripts.gas_chemistry_checks import compare


@pytest.fixture(scope="module", params=["waccm3", "waccm4"])
def batch(request):
    """Bind each complete locked network once."""
    return capacity.network(request.param, 1)


def test_network(batch):
    """Detect a lost product even when the other columns still agree."""
    actual, record = observe(batch, "numpy")
    compare(batch, actual)
    record["closed_residual"] = {}
    capacity.check_elements(batch, record)
    assert len(record["closed_residual"]) == 6
    assert np.all(actual[:, :, -1] > 0)
    actual[0, 0, -1] = 0
    with pytest.raises(AssertionError):
        compare(batch, actual)
    record["mol_m3"] = actual.tolist()
    with pytest.raises(AssertionError):
        capacity.check_elements(batch, record)


def test_workspace_and_prescribed_oh(batch):
    """Require both scratch preflight and denial of a maintained radical."""
    pytest.importorskip("warp")
    from particula.dynamics.chemistry.adapter import GasChemistryAdapter
    from scripts.assess_chemistry_cost import scratch_bytes

    n = len(batch.names)
    assert scratch_bytes(batch) == {6: 476, 7: 556}[n]
    process = batch.process
    stiff = GasChemistry(process.bound, replace(process.solver, method="ros3"))
    assert scratch_bytes(replace(batch, process=stiff)) == {6: 1056, 7: 1348}[n]
    before = batch.state.gas.concentration.copy()
    for options in (dict(track_budget=True), dict(prescribed=["OH"])):
        unsupported = GasChemistry(process.bound, process.solver, **options)
        with pytest.raises(NotImplementedError, match="gas budgets"):
            GasChemistryAdapter().plan(unsupported, batch.state)
    np.testing.assert_array_equal(batch.state.gas.concentration, before)


def test_stiff_control():
    """Check the independent stiff reference, work and exact batch bound."""
    pytest.importorskip("warp")
    from scripts.assess_chemistry_cost import ensemble, scratch_bytes

    amounts = np.geomspace(0.1, 2, 4)
    state, process = ensemble(amounts)
    case = capacity.robertson(state, process, amounts)
    assert scratch_bytes(case) == 4 * 396
    actual, record = observe(case, "numpy")
    compare(case, actual)
    assert np.sum(np.asarray(record["interval_work"])[:, :, 1]) > 0


def test_reject_unmeasured_batch():
    """Do not allocate anything for a larger box request."""
    pytest.importorskip("warp")
    from scripts.assess_chemistry_cost import pilot

    with pytest.raises(ValueError, match="unsupported pilot"):
        pilot("waccm3", 9)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_prepared_network(batch, device):
    """Exercise the supported combination and reject the extra gas budget."""
    wp = pytest.importorskip("warp")
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    from particula import ProcessRegistry
    from particula.dynamics.chemistry.adapter import GasChemistryAdapter

    actual, record = observe(batch, device)
    compare(batch, actual, device=device)
    assert record["restart"]["time_s"] == 20
    registry = ProcessRegistry()
    registry.register(GasChemistry, GasChemistryAdapter())
    process = batch.process
    before = batch.state.gas.concentration.copy()
    maintained = GasChemistry(process.bound, process.solver, prescribed=["OH"])
    with pytest.raises(NotImplementedError, match="gas budgets"):
        maintained.prepare(
            batch.state,
            device=device,
            time_step=batch.step,
            process_registry=registry,
        )
    np.testing.assert_array_equal(batch.state.gas.concentration, before)


@pytest.mark.parametrize(
    "peak, used", [(16 * 1024**2 + 1, 0), (1, 2 * 1024**3 + 1)]
)
def test_memory_ceiling(monkeypatch, peak, used):
    """Trip each ceiling independently without allocating the requested bytes."""
    from types import SimpleNamespace

    wp = pytest.importorskip("warp")
    from scripts.assess_chemistry_cost import _memory

    monkeypatch.setattr(wp, "synchronize_device", lambda device: None)
    monkeypatch.setattr(wp, "get_mempool_used_mem_high", lambda device: peak)
    with pytest.raises(MemoryError, match="pilot memory limit"):
        _memory(
            SimpleNamespace(
                total_memory=8 * 1024**3, free_memory=8 * 1024**3 - used
            )
        )


@pytest.mark.parametrize(
    ("failure", "error", "actions"),
    [
        ("sync", RuntimeError, ["prepare"]),
        ("memory", MemoryError, ["prepare"]),
        ("prepare", TimeoutError, ["prepare"]),
        ("step", TimeoutError, ["prepare", "step"]),
        ("snapshot", TimeoutError, ["prepare", "step", "snapshot"]),
        (
            "checkpoint",
            TimeoutError,
            ["prepare", "step", "snapshot", "checkpoint"],
        ),
    ],
)
def test_timed_failure_closes_owner(monkeypatch, failure, error, actions):
    """No stage after a failed boundary may run, even after preparation."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    wp = pytest.importorskip("warp")
    from scripts import assess_chemistry_cost as cost

    events = []
    device = SimpleNamespace(
        native="cuda:0",
        total_memory=3 * 1024**3,
        free_memory=0 if failure == "memory" else 3 * 1024**3,
    )

    @contextmanager
    def prepare(case, backend):
        events.append("prepare")
        try:
            yield SimpleNamespace(
                device=device,
                current_time=1,
                step=lambda: events.append("step"),
                snapshot=lambda: events.append("snapshot"),
                checkpoint=lambda: events.append("checkpoint"),
            )
        finally:
            events.append("close")

    def sync(target):
        if failure == "sync":
            raise RuntimeError("synchronization failed")

    monkeypatch.setattr(cost, "_owner", prepare)
    monkeypatch.setattr(
        cost, "perf_counter", lambda: 11.0 if failure in events else 0.0
    )
    monkeypatch.setattr(wp, "synchronize_device", sync)
    monkeypatch.setattr(wp, "get_device", lambda target: device)
    monkeypatch.setattr(wp, "get_mempool_used_mem_high", lambda target: 0)
    with pytest.raises(error):
        cost._sample(None, "cuda:0", {"time_s": [1, 2]})
    assert events == [*actions, "close"]


@pytest.mark.parametrize(
    "failure", ["prepare", "resume", "restored_snapshot", None]
)
def test_verification_lifetime(monkeypatch, failure):
    """Check scratch on both plans and enforce memory while owners are live."""
    pytest.importorskip("warp")
    from particula.dynamics.chemistry.adapter import GasChemistryAdapter
    from particula.execution.prepared import PreparedSimulation
    from scripts.assess_chemistry_cost import SCRATCH_LIMIT
    from scripts.gas_chemistry_fixtures import decay

    owners, limits, stages = [], [], []
    enter = PreparedSimulation.__enter__
    plan = GasChemistryAdapter.plan

    def opened(owner):
        owners.append(owner)
        return enter(owner)

    def planned(adapter, *args, **kwargs):
        limits.append(adapter.workspace_bytes)
        return plan(adapter, *args, **kwargs)

    def check(stage):
        assert not owners[-1].closed
        stages.append(stage)
        if stage == failure:
            raise MemoryError("simulated limit")

    monkeypatch.setattr(PreparedSimulation, "__enter__", opened)
    monkeypatch.setattr(GasChemistryAdapter, "plan", planned)
    options = dict(
        adapter=GasChemistryAdapter(SCRATCH_LIMIT), device_check=check
    )
    if failure:
        with pytest.raises(MemoryError, match="simulated limit"):
            observe(decay(False), "cpu", **options)
    else:
        observe(decay(False), "cpu", **options)
    cycle = ["step", "snapshot", "checkpoint"]
    expected = ["prepare", *cycle * 4, "resume", "restored_snapshot", *cycle]
    assert stages == (
        expected[: expected.index(failure) + 1] if failure else expected
    )
    assert limits == [8192] * (1 if failure == "prepare" else 2)
    assert len(owners) == len(limits) and all(owner.closed for owner in owners)


@pytest.mark.cuda
def test_pilot_verification_limits(monkeypatch):
    """Trace the actual pilot through assessment, both CUDA owners and replay."""
    wp = pytest.importorskip("warp")
    if not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    from scripts import assess_chemistry_cost as cost
    from scripts.gas_chemistry_fixtures import decay

    limits = []
    plan = cost.GasChemistryAdapter.plan

    def planned(adapter, *args, **kwargs):
        limits.append(adapter.workspace_bytes)
        return plan(adapter, *args, **kwargs)

    monkeypatch.setattr(cost.GasChemistryAdapter, "plan", planned)
    # The suite may share a busy board. Check sampling independently of load.
    monkeypatch.setattr(cost, "_memory", lambda device: {"device_used": 123})
    _, samples = cost._verify(decay(False), wp.get_device("cuda:0"))
    assert limits == [8192, 8192]
    cycle = ["step", "snapshot", "checkpoint"]
    assert [s["stage"] for s in samples] == [
        "prepare",
        *cycle * 4,
        "resume",
        "restored_snapshot",
        *cycle,
    ]
    assert all(s["device_used"] == 123 for s in samples)
