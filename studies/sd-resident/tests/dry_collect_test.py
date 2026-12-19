"""Exercise collection and fault handling without importing Warp or Particula."""

import json
from dataclasses import make_dataclass
from types import SimpleNamespace

import dry_checks
import dry_collect as driver
import dry_score
import numpy as np
import observables
import pytest

MASS = 1400 * observables.V0
ARM = (1, 64)


def _state(loss):
    """Turn 2 * loss A singles into dimers, leaving one empty slot per pair."""
    tags = np.zeros((8192, 2))
    tags[::2, 0] = 1
    tags[1::2, 1] = 1
    tags[: 2 * loss : 2, 0] = 0
    tags[2 * loss : 4 * loss : 2, 0] = 2
    sizes = tags @ [1, 8]
    return SimpleNamespace(
        population=(sizes > 0).astype(float)[None],
        masses=(tags * [MASS, 8 * MASS])[None],
        charge=np.zeros((1, 8192)),
        density=np.full(2, 1400.0),
        volume=np.array([8.192e-10]),
        radii=(1e-8 * np.cbrt(sizes))[None],
    )


def _status(path, clock):
    loss = clock * 5
    fields = dict(
        box_id=path,
        weight=1,
        passes=64,
        completed=64 * clock // 40,
        time=clock,
        members=8192 - loss,
        total_events=loss,
        total_loss=loss,
        species=(4096 * MASS, 32768 * MASS),
        volume=36864 * MASS / 1400,
        rng_words_consumed=clock * 50,
        rng_pool_size=64 * (16384 + 256),
        max_volume_index=4096,
        algorithm_mode="optimized",
        identity="fixture",
    )
    return make_dataclass("Status", fields.keys())(**fields)


def _run(path):
    rng = np.random.PCG64([0x47324201, 2, *ARM, path])
    rng.advance(2000)
    return SimpleNamespace(
        status_20s=_status(path, 20),
        status_40s=_status(path, 40),
        snapshot_20s=_state(100),
        snapshot_40s=_state(200),
        identity="fixture",
        algorithm_mode="optimized",
        pcg64_state_40s=rng.state,
    )


def test_design():
    """Keep the seven original ranges and smoke mutually disjoint."""
    replay = driver._design("replay")
    assert list(replay) == [(0, 0)] + [
        (w, p) for w in (1, 2, 4) for p in (32, 64)
    ]
    assert replay[0, 0] == range(21000000, 21001024)
    for i, ids in enumerate(list(replay.values())[1:]):
        assert ids == range(22000000 + 1000 * i, 22000256 + 1000 * i)
    ranges = [*replay.values(), *driver._design("smoke").values()]
    assert len({i for ids in ranges for i in ids}) == 2569
    with pytest.raises(ValueError):
        driver._design("fresh")


@pytest.fixture
def simulated(monkeypatch, tmp_path):
    """Check launch arguments and that attempts reached disk before work."""

    def attempted():
        return json.loads(
            (tmp_path / "audit.jsonl").read_text().splitlines()[-1]
        )["attempt"]

    def direct(path):
        assert attempted() == [path]
        values = [observables.grouped(_state(i), MASS, 8) for i in (100, 200)]
        return values, 200, 200, None

    def batch(boxes, *, box_ids, time_step, algorithm_mode):
        assert attempted() == list(box_ids)
        assert len(boxes) == len(box_ids) == 8
        assert time_step == 0.625 and algorithm_mode == "optimized"
        return [_run(path) for path in box_ids]

    sync = []
    resident = SimpleNamespace(
        run_resident_batch=batch,
        _resident_identity=lambda *args: "fixture",
    )
    wp = SimpleNamespace(synchronize_device=sync.append)
    monkeypatch.setattr(driver, "_backend", lambda: (wp, resident))
    monkeypatch.setattr(driver, "_initialize", lambda: {})
    monkeypatch.setattr(driver, "_sources", lambda mode: {})
    monkeypatch.setattr(driver.time_paths, "individual", direct)
    monkeypatch.setattr(driver.time_paths, "fresh", lambda w: (_state(0), MASS))
    return resident, sync


def test_smoke(tmp_path, simulated):
    """Produce both clocks in scorer format while excluding smoke IDs."""
    driver.collect("smoke", tmp_path)
    assert simulated[1] == ["cuda:0"]
    lines = (tmp_path / "pending").read_text().splitlines()
    rows = [dry_score._trajectory(json.loads(line)) for line in lines]
    assert [path for _, path, _ in rows] == list(range(24000000, 24000009))
    assert [arm for arm, _, _ in rows] == [(0, 0)] + [ARM] * 8
    for _, _, x in rows:
        assert [row[0] for row in x] == [8092, 7992]
    with pytest.raises(ValueError, match="unexpected arm or id"):
        dry_score.score(lines)
    with pytest.raises(FileExistsError):
        driver.collect("smoke", tmp_path)


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("drop", "shorter than argument 1"),
        ("reorder", "resident path 24000001: wrong box"),
        ("mutation", "caller input changed"),
        ("device", "device failure"),
    ],
)
def test_failed_batch(tmp_path, simulated, fault, reason):
    """Retain the attempted eight and the error without producing a journal."""
    resident, _ = simulated
    original = resident.run_resident_batch

    def broken(boxes, **kwargs):
        runs = original(boxes, **kwargs)
        if fault == "drop":
            return runs[:-1]
        if fault == "reorder":
            return runs[::-1]
        if fault == "mutation":
            boxes[0].charge[0, 0] = 1
            return runs
        raise ValueError("device failure")

    resident.run_resident_batch = broken
    with pytest.raises(ValueError, match=reason):
        driver.collect("smoke", tmp_path)
    records = [
        json.loads(line)
        for line in (tmp_path / "audit.jsonl").read_text().splitlines()
    ]
    assert records[4]["attempt"] == list(range(24000001, 24000009))
    assert records[-1]["error"]
    assert not (tmp_path / "pending").exists()


@pytest.mark.parametrize(
    "fault",
    ["charge", "free", "tags", "debit", "species", "volume", "clock", "rng"],
)
def test_bad_snapshot(fault):
    """Either observation or its status can invalidate the path."""
    run = _run(24000001)
    box, status = run.snapshot_20s, run.status_40s
    if fault == "charge":
        box.charge[0, 1] = 1
    elif fault == "free":
        box.masses[0, 0, 0] = MASS
    elif fault == "tags":
        box.masses[0, 1, 1] *= 0.5
    elif fault == "debit":
        status.members += 1
    elif fault == "species":
        status.species = (4096 * MASS * (1 + 3e-12), 32768 * MASS)
    elif fault == "volume":
        status.volume *= 1 + 3e-12
    elif fault == "clock":
        status.time = 20
    else:
        status.rng_words_consumed += 1
    with pytest.raises(ValueError):
        dry_checks.resident_path(run, ARM, 24000001, MASS, "fixture")


def test_preflight(monkeypatch):
    """Refuse foreign inputs and Warp CPU before a physical attempt."""
    monkeypatch.setattr(driver, "_git", lambda *args: "wrong")
    with pytest.raises(ValueError, match="pinned inputs"):
        driver._sources("replay")
    cpu = SimpleNamespace(is_cuda=False)
    with pytest.raises(ValueError, match="device"):
        driver._check_device(cpu, cpu)


def test_replay_schedule(monkeypatch, tmp_path):
    """Walk all IDs and batch boundaries using two fixed synthetic states."""
    values = [observables.grouped(_state(i), MASS, 8) for i in (100, 200)]
    direct, batches = [], []

    def individual(path):
        direct.append(path)
        return values, 200, 200, None

    def batch(arm, ids):
        batches.append((arm, ids))
        return [(values, {})] * len(ids)

    monkeypatch.setattr(driver.time_paths, "individual", individual)
    monkeypatch.setattr(driver, "_batch", batch)
    with (tmp_path / "audit").open("x") as audit:
        rows = driver._collect("replay", audit).splitlines()
    assert direct == list(range(21000000, 21001024))
    assert batches == [
        (arm, tuple(ids[start : start + 8]))
        for arm, ids in list(driver._design("replay").items())[1:]
        for start in range(0, 256, 8)
    ]
    assert len(rows) == 2560
    assert len(batches) == 192


def test_direct_debit(monkeypatch):
    """Reject a missing selection even with positive final loss."""
    values = [observables.grouped(_state(i), MASS, 8) for i in (100, 200)]
    monkeypatch.setattr(
        driver.time_paths, "individual", lambda path: (values, 199, 199, None)
    )
    with pytest.raises(ValueError, match="debit"):
        driver._reference(24000000)


def test_replay_collector_identity(monkeypatch):
    """Record the three Git blobs and reject edits before physical work."""
    objects = "launcher\nworker\nchecks"
    replies = {"status": "", "rev-parse": objects, "hash-object": objects}
    monkeypatch.setattr(driver, "_git", lambda command, *args: replies[command])
    assert driver._collector_objects() == {
        "collect.sh": "launcher",
        "dry_collect.py": "worker",
        "dry_checks.py": "checks",
    }
    replies["status"] = " M studies/sd-resident/dry_checks.py"
    with pytest.raises(ValueError, match="modified or untracked"):
        driver._collector_objects()
    replies["status"] = ""
    replies["hash-object"] = "launcher\nchanged\nchecks"
    with pytest.raises(ValueError, match="differs from HEAD"):
        driver._collector_objects()
