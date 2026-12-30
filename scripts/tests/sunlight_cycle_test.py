"""Small, offline synthetic cycle controls. Full matrix lives outside CI."""

import json
from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest
from numpy.testing import assert_allclose
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.execution.cpu_restart import (
    load_cpu_checkpoint,
    save_cpu_checkpoint,
)
from particula.execution.cpu_simulation import CPUSimulation
from studies.sunlight.cycle import (
    PPB,
    K,
    audit,
    initial,
    mechanism,
    simulation,
    trajectory,
)
from studies.sunlight.day import OPTICS_SHA256, Settings
from studies.sunlight.spectral import _CASE, _digest
from studies.sunlight.validate_cycle import admit, difference


def pulse(interpolation="linear"):
    """Give the rising and falling ramps different durations."""
    return dict(
        format="particula.photolysis/1",
        channel="light",
        branching_included=True,
        units="1/s",
        origin_utc="2025-07-01T06:00:00Z",
        times_s=[0, 20, 120, 180],
        series=dict(
            source="model",
            provenance="invented pulse",
            interpolation=interpolation,
            max_gap_s=300,
            values=[0.0, 0.002, 0.0, 0.0],
            qc=[0] * 4,
        ),
    )


@pytest.mark.parametrize("mode", ["linear", "previous"])
def test_pulse(mode):
    """A discontinuity inside a step must use the incoming stage limit."""
    history = pulse(mode)
    result = trajectory(history, step=60)
    other = trajectory(history, step=60, reverse=True)
    assert_allclose(result["trace_ppb"], other["trace_ppb"], rtol=0, atol=2e-5)
    e = np.array(result["extents_mol"])
    assert e[-1, 0] == e[-2, 0] > 0
    assert e[-1, 1] > e[-2, 1] > 0
    isolated = trajectory(history, k=0.0, step=60)
    dose = [0, 0.084, 0.12, 0.12] if mode == "linear" else [0, 0.08, 0.2, 0.2]
    assert_allclose(
        np.array(isolated["trace_ppb"])[:, 1],
        20 * np.exp(-np.array(dose)),
        rtol=0,
        atol=2e-5,
    )
    assert not np.any(np.array(isolated["extents_mol"])[:, 1])


def test_constant_equilibrium_and_zero():
    """Background starts with 40 ppb O₃. Solve k y(40+y)=J(20-y)."""
    history = pulse()
    history["series"]["values"] = [0.0] * 4
    dark = trajectory(history, step=60)
    assert not np.any(dark["extents_mol"])
    assert_allclose(
        dark["trace_ppb"], [[0.0, 20.0, 0.0]] * 4, rtol=0, atol=1e-12
    )
    frequency = 0.1
    history["series"]["values"] = [frequency] * 4
    b = 40 + frequency / (K * PPB)
    equilibrium = (np.sqrt(b * b + 80 * frequency / (K * PPB)) - b) / 2
    result = trajectory(history, "background", step=60)
    assert result["trace_ppb"][-1][0] == pytest.approx(equilibrium, abs=2e-5)


@pytest.mark.parametrize("change", ["value", "provenance", "mechanism"])
def test_disk_restart_rejects_changed_binding(tmp_path, change):
    """Keep a valid series and network while changing the restart identity."""
    history = pulse()
    run, _ = simulation(history)
    run.step(33)
    path = tmp_path / "ramp.zip"
    save_cpu_checkpoint(run.checkpoint(), path)
    if change == "value":
        history["series"]["values"][1] *= 2
    if change == "provenance":
        history["series"]["provenance"] = "different"
    _, bound = simulation(history, k=2 * K if change == "mechanism" else K)
    with pytest.raises(ValueError):
        CPUSimulation.resume(load_cpu_checkpoint(path), bound)


def test_unsupported_configuration():
    """The custom study accepts one photolysis and scalar-atol RK23."""
    record = mechanism(K, False).to_dict()
    record["reactions"].append(dict(record["reactions"][0], id="other"))
    with pytest.raises(ValueError, match="only one photolysis"):
        ReactionMechanism.from_dict(record)
    run, _ = simulation(pulse())
    bound = mechanism(K, False).bind(run.snapshot().gas)
    with pytest.raises(ValueError, match="requires rk23"):
        GasChemistry(bound, ChemistrySolver(method="ros3"), photolysis=pulse())


def day():
    """Construct just enough of a day record to exercise the admission gate."""
    h = pulse()
    h["times_s"] = list(range(0, 86401, 300))
    h["series"].update(
        values=[0.0] * 289,
        qc=[0] * 289,
        provenance=f"original-synthetic v1 case={_CASE} spectrum="
        + _digest({}),
    )

    return dict(
        history=h,
        history_sha256=_digest(h),
        optics_sha256=OPTICS_SHA256,
        settings=vars(Settings()),
        spectrum={},
    )


@pytest.mark.parametrize(
    "bad",
    [
        "qc",
        "short",
        "channel",
        "gap",
        "source",
        "origin",
        "stale",
        "spectrum",
        "negative",
    ],
)
def test_reject_changed_day(bad):
    """A valid file hash alone cannot admit a malformed history."""
    record = day()
    raw = json.dumps(record).encode()
    digest = sha256(raw).hexdigest()
    assert admit(raw, digest, Settings()) == record["history"]
    h = record["history"]
    if bad == "qc":
        h["series"]["qc"][1] = 1
    elif bad == "short":
        h["times_s"][-1] -= 1
    elif bad == "channel":
        h["channel"] = "titration"
    elif bad == "gap":
        h["times_s"][1] += 1
    elif bad == "source":
        h["series"]["source"] = "other"
    elif bad == "origin":
        h.pop("origin_utc")
    elif bad == "spectrum":
        record["spectrum"]["changed"] = True
    else:
        h["series"]["values"][1] = -1 if bad == "negative" else 1
    record["history_sha256"] = _digest(h)
    raw = json.dumps(record).encode()
    with pytest.raises(ValueError):
        admit(
            raw,
            digest if bad == "stale" else sha256(raw).hexdigest(),
            Settings(),
        )


def test_trace_budget_separate_from_oxygen():
    """A trace error smaller than one reservoir ulp still fails its own gate."""
    state = initial("clean")[None, :]
    state[0, 0] += 0.95 * np.spacing(state[0, 3])
    with pytest.raises(ValueError, match="budget residual"):
        audit(
            "clean",
            state,
            np.zeros((1, 2)),
            np.zeros((1, 4)),
            np.array([[0, 20, 0]]),
        )


def test_trace_gate():
    """Use common times and test the absolute discrepancy independently."""
    coarse = dict(
        times_s=list(range(0, 86401, 300)), trace_ppb=np.zeros((289, 3))
    )
    fine = deepcopy(coarse)
    fine["trace_ppb"][1, 2] = 0.1
    assert difference(coarse, fine, 0.1)["min_ppb"] == [0, 0, -0.1]
    fine["trace_ppb"][1, 2] = np.nextafter(0.1, 1.0)
    with pytest.raises(ValueError, match="unresolved"):
        difference(coarse, fine, 0.1)


def test_two_disk_suffixes(tmp_path):
    """Exercise actual disk continuation at a rising ramp and its endpoint."""
    result = trajectory(
        pulse(), step=60, checkpoints=tmp_path, restart_times=(10, 20)
    )
    assert result["times_s"] == [0, 10, 20, 60, 120, 180]
    assert len(list(tmp_path.glob("*.zip"))) == 5


def test_equal_extent_fault(monkeypatch):
    """An equal shift cancels in net changes but fails the gross oracle."""
    original = GasChemistry.report

    def changed(self, state):
        report = original(self, state)
        for entry in report["channels"].values():
            entry["extent_mol_m3"] += PPB
        return report

    monkeypatch.setattr(GasChemistry, "report", changed)
    with pytest.raises(ValueError, match="unresolved channel"):
        trajectory(pulse())


@pytest.mark.parametrize("rate", [0.0, K / 2])
def test_dark_rate(rate):
    """Use the requested titration rate in the analytic dark check."""
    history = pulse()
    history["series"]["values"] = [0.0] * 4
    result = trajectory(history, "dark", step=60, k=rate)
    ratio = 5 / 40 * np.exp(-35 * PPB * rate * np.array(result["times_s"]))
    no = 35 * ratio / (1 - ratio)
    expected = np.column_stack((no, 25 - no, 35 + no))
    assert_allclose(result["trace_ppb"], expected, rtol=0, atol=2e-5)
    if not rate:
        assert_allclose(
            result["trace_ppb"], [[5, 20, 40]] * 4, rtol=0, atol=1e-13
        )
        assert not np.any(result["extents_mol"])


@pytest.mark.parametrize(
    ("mode", "splits"),
    [
        ("previous", (10, 20)),
        ("linear", ()),
        ("linear", (10,)),
        ("linear", (10, 20, 120)),
        ("linear", (20, 120)),
        ("linear", (10, 21)),
        ("linear", (130, 180)),
        ("linear", (True, 20)),
    ],
)
def test_invalid_splits(tmp_path, mode, splits):
    """Require exactly one interior linear ramp and a later interior knot."""
    with pytest.raises(ValueError, match="ramp and a knot"):
        trajectory(pulse(mode), checkpoints=tmp_path, restart_times=splits)
    assert not list(tmp_path.iterdir())


def test_fractional_splits(tmp_path):
    """Two checkpoints in the same second must survive independently."""
    history = pulse()
    history["times_s"][1] = 20.5
    splits = (20.25, 20.5)
    trajectory(history, step=60, checkpoints=tmp_path, restart_times=splits)
    paths = list(tmp_path.glob("split-*.zip"))
    assert sorted(load_cpu_checkpoint(path).time for path in paths) == list(
        splits
    )


def test_flat_linear_segment(tmp_path):
    """Linear interpolation alone cannot turn a plateau into a ramp."""
    history = pulse()
    history["series"]["values"][0] = history["series"]["values"][1]
    with pytest.raises(ValueError, match="ramp and a knot"):
        trajectory(history, checkpoints=tmp_path, restart_times=(10, 20))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (60, [0, 60, 120, 180, 180.25]),
        (37.5, [0, 37.5, 75, 112.5, 150, 180.25]),
    ],
)
def test_fractional_end(step, expected):
    """Preserve all outer boundaries before a partial final interval."""
    history = pulse()
    history["times_s"][-1] = 180.25
    result = trajectory(history, step=step)
    assert result["times_s"] == expected
    assert np.all(np.diff(result["times_s"]) <= step)


@pytest.mark.parametrize(
    ("knots", "step", "rate"),
    [
        ([0, 0.35, 0.82, 1], np.float32(0.1), 0.0),
        ([0, 20, 120, 180], np.float32(37.6), K),
    ],
)
def test_validated_outer_clock(knots, step, rate):
    """Use the owner's float clock and keep the full record JSON-safe."""
    history = pulse()
    history["times_s"] = knots
    owner, _ = simulation(history, step=step, k=rate)
    expected = trajectory(history, step=owner.time_step, k=rate)
    actual = trajectory(history, step=step, k=rate)
    assert json.dumps(actual, allow_nan=False) == json.dumps(
        expected, allow_nan=False
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("optics_sha256", "0" * 64),
        ("settings", vars(Settings(streams=4))),
        ("history_sha256", "0" * 64),
        ("source", "measurement"),
        ("interpolation", "previous"),
        ("max_gap_s", 301),
    ],
)
def test_study_admission(field, value):
    """Each library-valid substitution violates one study requirement."""
    record = day()
    if field in record:
        record[field] = value
    else:
        record["history"]["series"][field] = value
        record["history_sha256"] = _digest(record["history"])
    raw = json.dumps(record).encode()
    with pytest.raises(ValueError, match="invalid synthetic day"):
        admit(raw, sha256(raw).hexdigest(), Settings())


@pytest.mark.parametrize("fault", ["negative inventory", "oracle mismatch"])
def test_audit_stops(fault):
    """Separate tiny negative amounts from a bad reference trajectory."""
    state = initial("clean")[None, :]
    reference = np.array([[0.0, 20.0, 0.0]])
    if fault == "negative inventory":
        state[0, 0] = -1e-20
    else:
        reference[0, 0] = np.nextafter(2e-5, np.inf)
    with pytest.raises(ValueError, match=fault):
        audit("clean", state, np.zeros((1, 2)), np.zeros((1, 4)), reference)


def test_oxygen_floor():
    """Cross the oxygen floor while keeping the mass residual in budget."""
    from studies.sunlight.cycle import AIR

    start = initial("clean")
    change = np.array([[0.0] * 4, [1.0, -1.0, 1.0, -1.0]]) * (20 * PPB)
    state = start + change
    # Offset part of the mass deficit with 90% of the trace tolerance.
    state[1, 2] += 0.9 * 20e-9 * PPB
    state[1, 3] = AIR * (0.2095 - 20e-9) - 65 * np.spacing(start[3])
    with pytest.raises(ValueError, match="oxygen floor"):
        audit(
            "clean",
            state,
            np.array([[0.0, 0.0], [20 * PPB, 0.0]]),
            change,
            np.array([[0.0, 20.0, 0.0], [20.0, 0.0, 20.0]]),
        )


def test_resumed_report_mismatch(monkeypatch, tmp_path):
    """Perturb only the second observation of the same split state."""
    original = GasChemistry.report
    seen = False

    def changed(self, state):
        nonlocal seen
        report = original(self, state)
        if report["time_s"] == 10:
            if seen:
                report["channels"]["light"]["extent_mol_m3"] += PPB
            seen = True
        return report

    monkeypatch.setattr(GasChemistry, "report", changed)
    with pytest.raises(ValueError, match="^restart mismatch$"):
        trajectory(pulse(), checkpoints=tmp_path, restart_times=(10, 20))


def test_restart_payload_mismatch(monkeypatch, tmp_path):
    """Change only the serialized final seed after all observations match."""
    from dataclasses import replace

    from studies.sunlight import cycle

    def changed(checkpoint, path):
        if path.name == "resumed-0.zip":
            checkpoint = replace(checkpoint, root_seed=checkpoint.root_seed + 1)
        save_cpu_checkpoint(checkpoint, path)

    monkeypatch.setattr(cycle, "save_cpu_checkpoint", changed)
    with pytest.raises(ValueError, match="restart payload mismatch"):
        trajectory(pulse(), checkpoints=tmp_path, restart_times=(10, 20))


def test_dark_analytic_mismatch(monkeypatch):
    """Both solvers follow a wrong start that the analytic control detects."""
    from studies.sunlight.cycle import CASE

    history = pulse()
    history["series"]["values"] = [0.0] * 4
    monkeypatch.setitem(CASE["wet_ppb_NO_NO2_O3"], "dark", [4, 20, 40])
    with pytest.raises(ValueError, match="dark titration mismatch"):
        trajectory(history, "dark")
