"""Synthetic faults and accounting checks for the two-clock cost study."""

import io
import json
from contextlib import nullcontext
from dataclasses import asdict, make_dataclass
from types import SimpleNamespace

import dry_collect_test as fixture
import dry_cost as cost
import numpy as np
import observables
import paired
import pytest
from dry_checks import fingerprint


def test_design(monkeypatch):
    """Include cold and warm-up streams in uniqueness and order checks."""
    cases = list(cost.schedule())
    all_ids = [i for _, _, ids, _ in cases for i in ids]
    assert len(cases) == 31 and len(all_ids) == len(set(all_ids)) == 248
    assert min(all_ids) > max(max(ids) for ids in paired.DESIGN.values())
    arms = [(w, p) for w in (1, 2, 4) for p in (32, 64)]
    for r in range(6):
        group = [case for case in cases if case[0] == r]
        expected = arms[:1] if r == 0 else arms
        if r in (3, 5):
            expected = expected[::-1]
        assert [case[1] for case in group] == expected
        for _, arm, ids, order in group:
            j = arms.index(arm)
            start = 26000000 + 1000 * j + 8 * r
            assert ids == tuple(range(start, start + 8))
            assert order == (("numpy", "cuda"), ("cuda", "numpy"))[(j + r) % 2]
    monkeypatch.setitem(paired.DESIGN, arms[0], (26000000,))
    with pytest.raises(ValueError, match="reused"):
        list(cost.schedule())


def test_totals():
    """Never multiply a batch allocation or sum cumulative time points."""
    rows = [
        dict(status=dict(allocated_bytes=37, total_events=i, total_loss=2 * i))
        for i in (1, 2, 3, 4)
    ]
    assert cost._account(rows, 2) == dict(
        device_bytes=37,
        events20=3,
        loss20=6,
        loss_sq20=20,
        events40=7,
        loss40=14,
        loss_sq40=100,
    )
    rows[-1]["status"]["allocated_bytes"] += 1
    with pytest.raises(ValueError, match="allocation"):
        cost._account(rows, 2)
    with pytest.raises(ValueError, match="incomplete"):
        cost._account(rows[:-1], 2)


def _records(ids):
    cpu, gpu = [], []
    for path in ids:
        for clock in (20, 40):
            status = asdict(fixture._status(path, clock))
            rng = np.random.PCG64(paired._seed(fixture.ARM, path))
            rng.advance(status["rng_words_consumed"])
            state = fixture._state(5 * clock)
            row = dict(
                state=state,
                events=5 * clock,
                loss=5 * clock,
                rng=rng.state,
                sha256=fingerprint(state),
                x=observables.grouped(state, fixture.MASS, 8).tolist(),
            )
            cpu.append(dict(row, status=dict(status, backend="numpy")))
            gpu.append(dict(row, status=status, rng=rng.state))
    return cpu, gpu[::2] + gpu[1::2]


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("order", "wrong box"),
        ("cache", "full midpoint"),
        ("debit", "NumPy debit"),
        ("reduction", "observable"),
        ("late", "40 s: PCG64 cursor"),
        ("missing", "missing boundary"),
    ],
)
def test_actual_pair_checks(fault, reason):
    """Deliberately break one field or swap the clock-major output order."""
    ids = (17, 18)
    cpu, gpu = _records(ids)
    status_type = make_dataclass("Status", gpu[0]["status"].keys())

    def check(audit):
        cost._check(
            audit,
            fixture.ARM,
            ids,
            cpu,
            gpu,
            fixture.MASS,
            ("fixture", "fixture"),
            status_type,
        )

    check(io.StringIO())
    if fault == "order":
        gpu[0], gpu[1] = gpu[1], gpu[0]
    elif fault == "cache":
        gpu[0]["rng"]["uinteger"] ^= 1
    elif fault == "debit":
        cpu[0]["loss"] += 1
    elif fault == "reduction":
        gpu[0]["x"] = gpu[0]["x"].copy()
        gpu[0]["x"][1] *= 1.01
    elif fault == "late":
        gpu[2]["status"]["rng_words_consumed"] += 1
    else:
        gpu.pop()
    audit = io.StringIO()
    with pytest.raises(ValueError, match=reason):
        check(audit)
    if fault == "late":
        assert json.loads(audit.getvalue())["clock"] == 20


def test_second_segment_failure(monkeypatch, tmp_path):
    """Keep the first segment's raw snapshots, status and elapsed interval."""
    ids = tuple(range(8))
    run = [fixture._run(i) for i in ids]

    def fail():
        raise ArithmeticError("end failed")

    batch = SimpleNamespace(
        advance_to_midpoint=lambda: [r.status_20s for r in run],
        advance_to_end=fail,
        snapshots=lambda: [r.snapshot_20s for r in run],
        pcg64_states=lambda: [dict(state=i) for i in ids],
    )

    def launch(boxes, *, box_ids, time_step, algorithm_mode):
        assert box_ids == ids and len(boxes) == 8
        assert time_step == 0.625 and algorithm_mode == "optimized"
        return nullcontext(batch)

    monkeypatch.setattr(
        cost.collector,
        "_backend",
        lambda: (None, SimpleNamespace(open_resident_batch=launch)),
    )
    monkeypatch.setattr(
        cost.time_paths, "fresh", lambda w: (fixture._state(0), fixture.MASS)
    )
    ticks = iter([0, 3, 8, 41])
    monkeypatch.setattr(cost, "perf_counter_ns", lambda: next(ticks))
    with pytest.raises(ArithmeticError, match="end failed"):
        cost._measure(tmp_path, "cuda", fixture.ARM, ids)
    raw = json.loads((tmp_path / "0-cuda.json").read_text())
    assert raw["time_ns"] == 36 and raw["pause_ns"] == 5
    assert len(raw["rows"]) == 8 and "end failed" in raw["error"]
    assert raw["rows"][7]["status"]["time"] == 20
    with np.load(tmp_path / "0-cuda.npz") as data:
        np.testing.assert_array_equal(
            data["7_masses"], run[7].snapshot_20s.masses
        )
    with pytest.raises(ValueError, match="incomplete"):
        cost._read(tmp_path, "cuda", fixture.ARM, ids)


def test_failed_measurement_stops_study(monkeypatch, tmp_path):
    """Never start another pair or write a table after a failed attempt."""
    attempts = []

    def fail(directory, audit, case):
        attempts.append(case)
        raise ValueError("late mismatch")

    monkeypatch.setattr(cost, "_sources", lambda: {})
    monkeypatch.setattr(cost, "_pair", fail)
    with pytest.raises(ValueError, match="late mismatch"):
        cost.evaluate(tmp_path)
    assert attempts == [next(cost.schedule())]
    rows = (tmp_path / "audit.jsonl").read_text().splitlines()
    assert len(json.loads(rows[0])["design"]) == 31
    assert "late mismatch" in json.loads(rows[-1])["error"]
    assert not (tmp_path / "costs.csv").exists()
