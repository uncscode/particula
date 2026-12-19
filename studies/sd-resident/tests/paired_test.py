"""Synthetic pair faults, independent of the installed CUDA runtime."""

import json
import sys
from types import SimpleNamespace

import dry_collect
import dry_collect_test as fixture
import numpy as np
import observables
import paired
import pytest
from dry_checks import fingerprint


def test_streams():
    """Freeze order, size and separation from replay and development IDs."""
    arms = [(w, p) for w in (1, 2, 4) for p in (32, 64)]
    assert list(paired.DESIGN) == arms
    for j, arm in enumerate(arms):
        start = 25000000 + j * 1000
        ids = paired.DESIGN[arm]
        assert ids == tuple(range(start, start + 8))
        for path in ids:
            assert paired._seed(arm, path) == [0x47324201, 2, *arm, path]
    reserved = [range(23000000, 23000008)]
    for mode in ("replay", "smoke"):
        reserved.extend(dry_collect._design(mode).values())
    fresh = {i for ids in paired.DESIGN.values() for i in ids}
    assert len(fresh) == 48 and min(fresh) > max(map(max, reserved))


def test_strict_threshold():
    """Accept one ULP below p, reject equality and detect either flip."""
    p = 0.125
    step = SimpleNamespace(
        pairs=np.array([[0, 3], [2, 1]]),
        tickets=np.array([np.nextafter(p, 0), p]),
        data=np.array([[1, p, 2], [1, p, 0]]),
    )
    before = np.array([4, 1, 1, 2])
    assert paired._decisions(before, np.array([2, 1, 1, 2]), step) == (1, 2)
    with pytest.raises(ValueError, match="pair 0 .*expected=2, observed=0"):
        paired._decisions(before, before, step)
    with pytest.raises(ValueError, match="pair 1 .*expected=0, observed=1"):
        paired._decisions(before, np.array([2, 0, 1, 2]), step)
    step.data[0, 2] = 1
    with pytest.raises(ValueError, match="reported transfer"):
        paired._decisions(before, np.array([2, 1, 1, 2]), step)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("tickets", "schedule at pass 1"),
        ("decision", "pass 1: decision or transfer mismatch at pair 0"),
    ],
)
def test_numpy_pass_fault(monkeypatch, fault, reason):
    """Feed a defective first step through the real NumPy audit loop."""
    box = fixture._state(0)
    path = 17
    rng = np.random.Generator(np.random.PCG64([0x47324201, 2, 1, 64, path]))
    initial = SimpleNamespace(
        completed=0,
        snapshot=lambda: box,
        stream=json.dumps(rng.bit_generator.state),
    )
    pairs = rng.permutation(8192).reshape(-1, 2)
    tickets = rng.random(len(pairs))
    data = np.zeros((len(pairs), 3))
    if fault == "tickets":
        tickets[:2] = tickets[1::-1].copy()
    else:
        # The first ticket must be accepted, but the counts never change.
        data[0, 1] = np.nextafter(tickets[0], 1.0)
    window = SimpleNamespace(
        box_id=path,
        weight=1,
        passes=64,
        backend="numpy",
        completed=1,
        time=0.625,
        stream=json.dumps(rng.bit_generator.state),
        counts=box.population.tobytes(),
    )
    step = SimpleNamespace(
        window=window, pairs=pairs, tickets=tickets, data=data
    )
    model = SimpleNamespace(
        _start=lambda *args, **kwargs: initial,
        _advance=lambda windows: (step,),
    )
    monkeypatch.setitem(
        sys.modules,
        "particula.dynamics.coagulation.particle_resolved_step",
        SimpleNamespace(_brownian_window=model),
    )
    with pytest.raises(ValueError, match=reason):
        next(paired._numpy(box, fixture.MASS, fixture.ARM, path))


@pytest.fixture
def batch(monkeypatch, tmp_path):
    """Drive both comparison boundaries with known, valid synthetic states."""
    arm = fixture.ARM
    ids = paired.DESIGN[arm]
    runs = [fixture._run(path) for path in ids]
    sync = []
    journal = tmp_path / "pairs.jsonl"

    def last():
        return json.loads(journal.read_text().splitlines()[-1])

    def launch(boxes, *, box_ids, time_step, algorithm_mode):
        assert last()["cuda_attempt"] == list(ids)
        assert box_ids == ids and time_step == 0.625 and len(boxes) == 8
        assert algorithm_mode == "optimized"
        return runs

    def numpy(box, mass, setting, path):
        assert sync == ["cuda:0"] and last()["numpy_attempt"] == path
        assert setting == arm
        for clock in (20, 40):
            rng = np.random.PCG64([0x47324201, 2, 1, 64, path])
            rng.advance(50 * clock)
            state = fixture._state(5 * clock)
            yield (
                state,
                dict(
                    time=clock,
                    events=5 * clock,
                    loss=5 * clock,
                    rng=rng.state,
                    totals=vars(fixture._status(path, clock)),
                    sha256=fingerprint(state),
                    x=observables.grouped(state, mass, 8).tolist(),
                ),
            )

    resident = SimpleNamespace(
        run_resident_batch=launch, _resident_identity=lambda *args: "fixture"
    )
    wp = SimpleNamespace(synchronize_device=sync.append)
    monkeypatch.setattr(dry_collect, "_backend", lambda: (wp, resident))
    monkeypatch.setattr(dry_collect, "_initialize", lambda: {})
    monkeypatch.setattr(paired, "_sources", lambda: {})
    monkeypatch.setattr(paired, "_numpy", numpy)
    monkeypatch.setattr(paired, "DESIGN", {arm: ids})
    monkeypatch.setattr(
        paired.time_paths, "fresh", lambda w: (fixture._state(0), fixture.MASS)
    )
    return runs


def test_signed_budget_and_exact_fields(batch, tmp_path):
    """Allow reduction rounding and retain the sign even inside the limit."""
    batch[0].status_20s.volume *= 1 - 1e-14
    batch[0].status_40s.volume *= 1 + 1e-14
    paired.evaluate(tmp_path)
    rows = [
        json.loads(line)
        for line in (tmp_path / "pairs.jsonl").read_text().splitlines()
    ]
    pairs = [row for row in rows if "clock" in row]
    assert len(pairs) == 16 and (tmp_path / "sha256").exists()
    assert pairs[0]["cuda"]["delta"][2] < 0 < pairs[1]["cuda"]["delta"][2]
    assert all(row["dx"] == [0] * 30 for row in pairs)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("order", "wrong box"),
        ("cursor", "20 s: PCG64 cursor"),
        ("cache", "40 s: full PCG64"),
        ("slots", r"20 s: masses\(0, 401, 0\)"),
        ("clock", "wrong box, clock"),
        ("incomplete", "shorter"),
        ("debit", "number debit"),
    ],
)
def test_failed_pair(batch, tmp_path, fault, reason):
    """Localize the first bad comparison and keep an unsealed attempt."""
    run = batch[0]
    if fault == "order":
        batch.reverse()
    elif fault == "cursor":
        run.status_20s.rng_words_consumed += 1
    elif fault == "cache":
        run.pcg64_state_40s["uinteger"] ^= 1
    elif fault == "slots":
        for a in (run.snapshot_20s.masses[0], run.snapshot_20s.radii[0]):
            a[[401, 402]] = a[[402, 401]]
    elif fault == "clock":
        run.status_20s.time = 19
    elif fault == "incomplete":
        batch.pop()
    elif fault == "debit":
        run.status_20s.total_loss += 1
        run.status_20s.total_events += 1
    with pytest.raises(ValueError, match=reason):
        paired.evaluate(tmp_path)
    assert not (tmp_path / "sha256").exists()
    journal = (tmp_path / "pairs.jsonl").read_text().splitlines()
    assert "cuda_attempt" in json.loads(journal[2])
    assert "error" in json.loads(journal[-1])
    if fault == "clock":
        rejected = json.loads(journal[-2])
        assert rejected["rejected"] == paired.DESIGN[fixture.ARM][0]
        assert rejected["midpoint"]["time"] == 19
        assert rejected["end"]["time"] == 40
        assert rejected["final_rng"] == run.pcg64_state_40s


def test_cross_backend_totals():
    """Equal loss can mask different numbers of weighted events."""
    arm = (2, 32)
    path = 17
    state = fixture._state(0)
    rng = np.random.PCG64(paired._seed(arm, path))
    rng.advance(100)
    cpu = dict(
        time=20,
        events=6,
        loss=10,
        rng=rng.state,
        sha256=fingerprint(state),
        x=[1.0],
    )
    status = dict(
        time=20, total_events=7, total_loss=10, rng_words_consumed=100
    )
    gpu = dict(
        status=status, x=cpu["x"], sha256=cpu["sha256"], relative=[0.0] * 3
    )
    args = arm, path, 20, cpu, gpu, state, state, None
    with pytest.raises(ValueError, match="events CUDA - NumPy=1"):
        paired._compare(*args)
    status["total_events"] = 6
    paired._compare(*args)
    gpu["relative"][1] = -np.nextafter(paired.TOL, np.inf)
    with pytest.raises(ValueError, match="status inventory discrepancy"):
        paired._compare(*args)


def test_rounding_is_not_a_slot_or_observation_tolerance():
    """Retain an exact sign or one-ULP difference even for tiny SI values."""
    with pytest.raises(ValueError, match="observable"):
        paired._exact("observable", [1e-40], [np.nextafter(1e-40, 0)])
    with pytest.raises(ValueError, match="charge"):
        paired._exact("charge", [0.0], [-0.0])
