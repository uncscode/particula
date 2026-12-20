"""Small deterministic G5d6 admission, accounting and refusal checks."""

import json
from math import ceil
from types import SimpleNamespace

import numpy as np
import pytest
import timing_budget as plan
import timing_cuda as timing
from pilot import LEVELS
from timing_budget import B2, IDLE, QUIET, S2


def _matrix(protocol=plan.ORIGINAL):
    wet = [
        dict(key=[size, rep, offset, level, ids[0], len(ids)], total=0.1)
        for size, rep, offset, ids in plan.reference(protocol)
        for level in LEVELS
    ]
    score = []
    for key in plan.scoring(protocol):
        tiles = [0.01] * ceil(key[1] / 128)
        score.append(dict(key=list(key), total=0.5 + sum(tiles), tiles=tiles))
    return wet, score


def test_ledger():
    """Only variants share IDs. Every counter range is separate."""
    ids = [i for *_, chunk in plan.reference() for i in chunk]
    assert ids == list(range(52_600_000, 52_600_288))
    assert [
        len(c) for size, rep, _, c in plan.reference() if size == 45 and not rep
    ] == [32, 13]
    path, draw = 53_000_000, 0
    for n, count, _, start, first in plan.scoring():
        assert start == path and first == draw
        path += n + 768
        draw += count
    assert path < 61_000_000 and draw < plan.DRAWS


def test_accounting():
    """Charge tails, once-only work and guard margin exactly once."""
    wet, score = _matrix()
    elapsed = sum(r["total"] for r in wet + score) + 4
    report = plan.budget(wet, score, elapsed, 1)
    assert report["other"] == pytest.approx(3)
    assert report["overhead"] == pytest.approx(
        95 + 1.5 * (3 + 0.4 + 0.4 + 0.53)
    )
    for n, row in report["scenarios"].items():
        assert row["reference"] == pytest.approx(ceil(n / 32) * 0.6)
        assert report["scoring"][n]["scenario"] == pytest.approx(
            1.5 * (0.5 + 280001 * 0.01)
        )
        assert row["decision"] == ("infeasible" if n >= 220575 else "unpriced")


def test_prediction_miss():
    """Do not refit on a failed check, even if the fit would reject."""
    wet, score = _matrix()
    wet[-1]["total"] = 2
    score[-1]["total"] = 2
    report = plan.budget(wet, score, 100, 1)
    assert not report["levels"]["grid"]["valid"]
    assert not report["scoring"][319433]["valid"]
    assert report["scenarios"][319433]["decision"] == "unpriced"
    assert report["scenarios"][319433]["reference"] is None
    for row in wet:
        if row["key"][3] == "base":
            row["total"] = 1
    assert (
        plan.budget(wet, score, 100, 1)["scenarios"][319433]["decision"]
        == "infeasible"
    )


@pytest.mark.parametrize(
    "fault", ["duplicate", "missing", "nan", "overlap", "tile", "elapsed"]
)
def test_invalid(fault):
    """Reject incomplete, duplicated and impossible timing records."""
    wet, score = _matrix()
    if fault == "duplicate":
        wet[-1] = wet[0]
    if fault == "missing":
        score.pop()
    if fault == "nan":
        wet[0]["total"] = np.nan
    if fault == "overlap":
        score[1]["total"] = 0.1
    if fault == "tile":
        score[-1]["tiles"].pop()
    with pytest.raises(ValueError):
        plan.budget(wet, score, 2 if fault == "elapsed" else 100, 1)


@pytest.mark.parametrize(
    "data",
    [
        [],
        [{"failure": "solver"}, {"completed": 1}],
        [{"wet_attempt": 1}],
        [{"score_attempt": 1}, {"completed": 1}],
    ],
)
def test_partial(tmp_path, data):
    """Keep failed attempts terminal."""
    path = tmp_path / "partial"
    path.write_text("\n".join(map(json.dumps, data)))
    with pytest.raises(ValueError):
        timing.report(path, 10, 1)


def test_synthetic():
    """Check the small periodic oracle and detect wrong work counts."""
    samples = timing._samples(267, 1000)
    data = []
    for i, s in enumerate(samples):
        assert s.validate(i) == (128 if i else 267)
        x = np.concatenate(
            (s.values, s.values[:, 1:] - s.values[:, :1]), axis=1
        )
        data.append(np.stack([x.mean(0), x.min(0), x.max(0)], axis=-1))
    result = dict(
        signed=np.zeros((7, 4, 32)),
        percentile=np.zeros((7, 4, 32, 2)),
        collapsed=np.zeros((7, 4, 32), bool),
        small=np.zeros(7, bool),
        summary=np.array(data),
        draws=200,
        first=10,
        prefix=plan.RESAMPLE,
        paths=4096,
        rows=128,
        indices=200 * (267 + 768),
        chunks=14,
        workspace_bytes=timing.gpu.workspace_bytes(
            [267] + [128] * 6, 128, 4096, 1201
        ),
        rank_bound=None,
        rank_bracket=None,
        rank_sensitive=None,
        inference=False,
    )
    timing._verify(samples, result, 200, 10, [1, 1])
    for field in ("chunks", "indices", "first", "prefix", "workspace_bytes"):
        with pytest.raises(ArithmeticError):
            timing._verify(samples, {**result, field: 0}, 200, 10, [1, 1])
    result["summary"][1, 1, 1, 1] = 1
    with pytest.raises(ArithmeticError):
        timing._verify(samples, result, 200, 10, [1, 1])


def _receipts(n, times):
    chunks = 6 + ceil(n / 4096)
    return [
        [[0, 0, 0, 7, 7, 1, 0, 0, 0], 0.125],
        [[0, 7, 0, 0, 0, 0, 0, 0, 0], 0.25],
        *[[[chunks] * 3 + [0, 0, 1, 1, 0, 0], t] for t in times],
        [[0, 0, 0, 0, 0, 0, 0, 1, 0], times[-1] + 0.0625],
    ]


def _ledger(protocol):
    """Construct an ordered ledger without dispatching any work."""
    wet, score = _matrix(protocol)
    records = [
        dict(
            device="cuda:0",
            name="NVIDIA GeForce RTX 5060",
            wet_prefix=protocol.wet,
            fixture=protocol.fixture,
            resample=protocol.resample,
            levels=LEVELS,
            reference=list(plan.reference(protocol)),
            scoring=list(plan.scoring(protocol)),
        )
    ]
    if protocol != plan.ORIGINAL:
        records[0].update(protocol=protocol.version, algorithm_mode="optimized")
    if protocol == S2:
        records[0]["score_mode"] = "optimized"
    for row in wet:
        if protocol != plan.ORIGINAL:
            row["algorithm_mode"] = "optimized"
            if row["key"][:3] == [256, 0, 0]:
                first = row["key"][4]
                row["match"] = dict(
                    algorithm_mode="reference",
                    ids=list(range(first, first + 32)),
                    total=1,
                )
        records.extend([dict(wet_attempt=row["key"]), dict(wet=row)])
    for row in score:
        n, draws, _, _, first = row["key"]
        counters = dict(
            prefix=protocol.resample,
            first=first,
            draws=draws,
            chunks=(6 + ceil(n / 4096)) * ceil(draws / 128),
            indices=(n + 768) * draws,
            paths=4096,
            rows=128,
            workspace_bytes=timing.gpu.workspace_bytes(
                [n] + [128] * 6, 128, 4096, 1201
            ),
            inference=False,
            rank_bound=None,
            rank_bracket=None,
            rank_sensitive=None,
            small=[False] * 7,
            collapsed=np.zeros((7, 4, 32), dtype=bool).tolist(),
        )
        if protocol == S2:
            times = [0.25 + i / 128 for i in range(1, len(row["tiles"]) + 1)]
            row.update(
                algorithm_mode="optimized",
                inputs="a" * 64,
                receipts=_receipts(n, times),
                tiles=[1 / 128] * len(times),
                total=0.5 + len(times) / 128,
            )
        records.extend(
            [
                dict(score_attempt=row["key"]),
                dict(returned=row["key"], result=counters, tile_s=row["tiles"]),
                dict(
                    score=dict(
                        **row,
                        setup=0.25,
                        finish=0.125,
                        workload=row["total"] - 0.125,
                    )
                ),
            ]
        )
    records.append(dict(completed=98))
    return records


@pytest.fixture
def ledger():
    """The original archive has no mode fields."""
    return _ledger(plan.ORIGINAL)


@pytest.fixture
def read(tmp_path):
    """Exercise JSON types through the offline entry point."""
    path = tmp_path / "ledger"

    def replay(items, elapsed=100, admission=1, protocol=plan.ORIGINAL):
        path.write_text("\n".join(map(json.dumps, items)))
        return timing.report(path, elapsed, admission, protocol)

    return replay


def test_ordered_report(ledger, read):
    """Reject missing headers, swapped events and delayed or double charges."""
    records = ledger
    assert read(records) == plan.budget(*_matrix(), 100, 1)
    for altered in (
        records[1:],
        records[:1] + records[2:3] + records[1:2] + records[3:],
        records[:-1] + records[-2:],
        records[:-2] + records[-1:],
    ):
        with pytest.raises(ValueError):
            read(altered)
    counters = records[-3]["result"]
    counters["indices"] -= 1
    with pytest.raises(ValueError):
        read(records)
    counters["indices"] += 1
    records[-2]["score"]["finish"] += 0.1
    with pytest.raises(ValueError):
        read(records)


def test_timer_scopes(ledger, read):
    """Only call totals must fit. The final guard precedes completion."""
    wet, score = _matrix()
    total = sum(r["total"] for r in wet + score)
    ledger[-1]["completed"] = total
    assert read(ledger) == plan.budget(wet, score, 100, 1)
    ledger[-1]["completed"] = 220.01
    read(ledger, elapsed=222)
    for invalid in (1, total - 0.01, 99.1, np.inf, np.nan, True):
        ledger[-1]["completed"] = invalid
        with pytest.raises(ValueError):
            read(ledger)


@pytest.mark.parametrize("field", ["admission", "wet", "score", "tile"])
def test_boolean_seconds(ledger, read, field):
    """True must not silently add one second to a duration."""
    if field == "wet":
        ledger[2]["wet"]["total"] = True
    if field == "score":
        ledger[-2]["score"]["total"] = True
    if field == "tile":
        row = ledger[-2]["score"]
        row["total"] += 0.99
        row["workload"] += 0.99
        row["tiles"][0] = True
    with pytest.raises(ValueError):
        read(ledger, admission=True if field == "admission" else 1)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("paths", 1),
        ("rows", 1),
        ("workspace_bytes", 0),
        ("rank_bound", 0.1),
        ("rank_bracket", []),
        ("rank_sensitive", False),
        ("inference", True),
        ("small", [True] + [False] * 6),
        ("small", [0] * 7),
        ("collapsed", []),
        ("collapsed", np.ones((7, 4, 32), dtype=bool).tolist()),
    ],
)
def test_returned_metadata(ledger, read, key, value):
    """Reject altered layout, rank claims and unsupported diagnoses."""
    ledger[-3]["result"][key] = value
    with pytest.raises(ValueError):
        read(ledger)


def test_b2_allocation():
    """Disjoint paths and replicate ranges, paired only within a call."""
    batches = list(plan.reference(B2))
    assert [i for *_, ids in batches for i in ids] == list(
        range(71_000_000, 71_002_064)
    )
    assert [(n, rep, offset, len(ids)) for n, rep, offset, ids in batches] == [
        (1, 0, 0, 1),
        (8, 0, 0, 8),
        *((n, r, 0, n) for n in (32, 128, 256) for r in range(3)),
        *((269, r, i, n) for r in range(3) for i, n in [(0, 256), (256, 13)]),
    ]
    old = {plan.WET, plan.FIXTURE, plan.RESAMPLE, 0x47354231}
    assert len(old | {B2.wet, B2.fixture, B2.resample}) == 7
    path, draw = 72_000_000, 0
    for n, count, _, start, first in plan.scoring(B2):
        assert (start, first) == (path, draw)
        path += n + 768
        draw += count
    assert (path, draw) == (76_025_792, 38_861)


@pytest.mark.parametrize(("previous", "current"), [(B2, QUIET), (QUIET, IDLE)])
def test_new_allocation(read, previous, current):
    """Shift the entire allocation, including unlaunched checks and fixtures."""
    for layout in (plan.reference, plan.scoring):
        for old, new in zip(layout(previous), layout(current), strict=True):
            assert old[:3] == new[:3]
            if layout is plan.reference:
                assert tuple(i + 10_000_000 for i in old[3]) == new[3]
            else:
                assert (old[3] + 10_000_000, old[4]) == new[3:]
    prefixes = {0x47354231}
    for experiment in (plan.ORIGINAL, B2, QUIET, IDLE):
        prefixes.update(
            (experiment.wet, experiment.fixture, experiment.resample)
        )
    assert len(prefixes) == 13
    records = _ledger(current)
    with pytest.raises(ValueError):
        read(records, protocol=previous)
    records[0]["protocol"] = previous.version
    with pytest.raises(ValueError):
        read(records, protocol=current)


@pytest.mark.parametrize("size", [1, 13, 256])
def test_b2_dispatch(tmp_path, monkeypatch, size):
    """Intercept the actual CUDA admission boundary before any allocation."""

    class StopLaunchError(Exception):
        pass

    def admission(device, n):
        assert device == "cuda:0" and n == size
        raise StopLaunchError

    monkeypatch.setattr(timing.wp, "synchronize_device", lambda _: None)
    monkeypatch.setattr(
        timing.validation.cuda_path, "_optimized_device", admission
    )
    monkeypatch.setattr(timing.validation, "_guard", lambda _: {})
    monkeypatch.setattr(timing, "_guard", lambda _: {})
    monkeypatch.setattr(
        timing, "_tickets", lambda *_: timing.validation.CONTROL
    )
    with (tmp_path / "ledger").open("x") as log, pytest.raises(StopLaunchError):
        timing._reference(log, 0, size, 0, 0, tuple(range(size)), B2)
    attempt = json.loads(
        (tmp_path / "0/base.jsonl").read_text().splitlines()[0]
    )
    assert attempt["algorithm_mode"] == "optimized"


def test_b2_cross_check():
    """Padding can differ, named fields and frames cannot."""
    dtype = np.dtype([("flag", "i1"), ("time", "f8")], align=True)
    a = SimpleNamespace(path_id=1, flights=np.zeros(1, dtype))
    b = SimpleNamespace(path_id=1, flights=a.flights.copy())
    b.flights.view("u1")[1] = 42
    row = dict(path_id=1, frames=[{"time": 1}])
    timing._equal([a], [b], [row], [row])
    for field in (dict(path_id=2), dict(frames=[])):
        with pytest.raises(ArithmeticError):
            timing._equal([a], [b], [row], [{**row, **field}])
    b.flights["time"] = 1e-23
    with pytest.raises(AssertionError):
        timing._equal([a], [b], [row], [row])


@pytest.mark.parametrize("protocol", [B2, QUIET, IDLE])
def test_b2_report(read, protocol):
    """Count the matched replay once in residual and never in the fit."""
    records = _ledger(protocol)
    result = read(records, protocol=protocol)
    assert result["matched_within_other"] == dict.fromkeys(LEVELS, 1)
    assert result["other"] == pytest.approx(
        99 - sum(r["total"] for xs in _matrix(protocol) for r in xs)
    )
    for n, row in result["scenarios"].items():
        assert row["reference"] == pytest.approx(ceil(n / 256) * 0.6)
        assert row["decision"] == "unpriced"
    with pytest.raises(ValueError):
        read(records)
    with pytest.raises(ValueError):
        read(_ledger(plan.ORIGINAL), protocol=protocol)


@pytest.mark.parametrize(
    "fault",
    ["mode", "match", "ids", "total", "missing", "order", "prefix", "overlap"],
)
@pytest.mark.parametrize("protocol", [B2, QUIET, IDLE, S2])
def test_b2_faults(fault, read, protocol):
    """Fail closed on the wrong mode, stream, timing or matched subset."""
    records = _ledger(protocol)
    row = next(r["wet"] for r in records if "match" in r.get("wet", {}))
    if fault == "mode":
        row["algorithm_mode"] = "reference"
    if fault == "match":
        row.pop("match")
    if fault == "ids":
        row["match"]["ids"].reverse()
    if fault == "total":
        row["match"]["total"] = True
    if fault == "missing":
        row.pop("total")
    if fault == "order":
        records[1:5] = records[3:5] + records[1:3]
    if fault == "prefix":
        records[-3]["result"]["prefix"] = plan.RESAMPLE
    if fault == "overlap":
        row["match"]["total"] = 90
    with pytest.raises(ValueError):
        read(records, protocol=protocol)


@pytest.mark.parametrize("offset", [0, 256])
@pytest.mark.parametrize("protocol", [B2, QUIET, IDLE])
def test_b2_prediction(offset, protocol):
    """A cheap neighbor must not mask a failed full or partial check."""
    wet, score = _matrix(protocol)
    for row in wet:
        if row["key"][:4] == [269, 2, offset, "base"]:
            row["total"] = 0.16
        if row["key"][0] in (32, 128):
            row["total"] = 0.8
    score[-1]["total"] = 2
    result = plan.budget(wet, score, 150, 1, protocol)
    base = result["levels"]["base"]
    assert base["prediction"] == pytest.approx(0.3)
    assert not base["valid"] and not result["scoring"][319433]["valid"]
    row = result["scenarios"][319433]
    assert row["reference"] is row["remaining"] is row["base"] is None
    assert row["decision"] == "unpriced"
    for row in wet:
        if row["key"][3] == "growth":
            row["total"] = 2
    result = plan.budget(wet, score, 150, 1, protocol)
    assert result["scenarios"][319433]["decision"] == "infeasible"
    assert result["scenarios"][52176]["decision"] == "unpriced"


def test_s2_allocation():
    """Exclude all prior timing and scoring allocations including S1."""
    old = {0x47354231, 0x47355344, 0x47355354}
    for p in (plan.ORIGINAL, B2, QUIET, IDLE):
        old.update((p.wet, p.fixture, p.resample))
        assert p.score_mode == "reference"
    assert len(old | {S2.wet, S2.fixture, S2.resample}) == len(old) + 3
    assert [i for *_, ids in plan.reference(S2) for i in ids] == list(
        range(101_000_000, 101_002_064)
    )
    path, draw = 102_000_000, 0
    calls = list(plan.scoring(S2))
    assert len(calls) == 26
    for n, draws, _, start, first in calls:
        assert (start, first) == (path, draw)
        path += n + 768
        draw += draws
    assert calls[-1] == (52176, 8193, 0, 106_025_792, 38_861)
    assert (path, draw) == (106_078_736, 47_054)


def test_s2_timers(tmp_path, monkeypatch):
    """Intercept the real timing hook with a deterministic wall clock."""
    receipts = _receipts(128, [0.5, 0.75, 0.875])
    ticks = iter([0, *(t for _, t in receipts), 1, 1.125])
    checked = []

    def workload(samples, draws, **kwargs):
        assert kwargs["algorithm_mode"] == "optimized"
        assert draws == 257 and len(samples) == 7
        for counts, _ in receipts:
            timing.gpu._check(None, counts)
        return {}

    monkeypatch.setattr(timing, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(timing, "_guard", lambda _: {})
    monkeypatch.setattr(timing, "_verify", lambda *_: None)
    monkeypatch.setattr(timing.wp, "synchronize_device", lambda _: None)
    monkeypatch.setattr(timing.gpu, "workload", workload)
    monkeypatch.setattr(timing.gpu, "_check", lambda _, c: checked.append(c))
    path = tmp_path / "clock"
    with path.open("x") as log:
        timing._score(log, 0, 128, 257, 0, 1000, 0, S2)
    row = json.loads(path.read_text().splitlines()[-1])["score"]
    assert checked == [c for c, _ in receipts]
    assert row["receipts"] == receipts
    assert row["setup"] == 0.25 and row["finish"] == 0.125
    assert row["tiles"] == [0.25, 0.25, 0.125]
    assert row["total"] - sum(row["tiles"]) == 0.5


def test_s2_receipts(read):
    """Reject misplaced preparation, a lost tail or a shifted setup cost."""
    records = _ledger(S2)
    read(records, protocol=S2)
    row = records[-2]["score"]
    stamps = row["receipts"]
    for bad in (
        stamps[:1] + stamps[2:],
        stamps[:2] + stamps[1:],
        stamps[:-2] + stamps[-1:],
        stamps[:-1],
        [stamps[1], stamps[0], *stamps[2:]],
        [stamps[0], [stamps[1][0], 0.2], *stamps[2:]],
        [*stamps[:-1], [stamps[-1][0], True]],
    ):
        row["receipts"] = bad
        with pytest.raises(ValueError):
            read(records, protocol=S2)
    row["receipts"] = stamps
    row["algorithm_mode"] = "reference"
    with pytest.raises(ValueError):
        read(records, protocol=S2)


@pytest.mark.parametrize("index", [-1, 4])
def test_s2_missed_check(index):
    """Neither check can train, replace or rescue the smallest estimate."""
    wet, score = _matrix(S2)
    before = plan.budget(wet, score, 100, 1, S2)["scoring"][52176]
    assert before["sustained"]["prediction"] == pytest.approx(1.5 * 1.15)
    assert before["valid"] and before["scenario"] is not None
    score[index]["total"] = 4
    after = plan.budget(wet, score, 100, 1, S2)["scoring"][52176]
    for k in ("fixed", "fill", "post", "prediction"):
        assert before[k] == after[k]
    assert not after["valid"] and after["scenario"] is None
