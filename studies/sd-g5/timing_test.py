"""Small deterministic G5d6 admission, accounting and refusal checks."""

import json
from math import ceil

import numpy as np
import pytest
import timing_budget as plan
import timing_cuda as timing
from pilot import LEVELS


def _matrix():
    wet = [
        dict(key=[size, rep, offset, level, ids[0], len(ids)], total=0.1)
        for size, rep, offset, ids in plan.reference()
        for level in LEVELS
    ]
    score = []
    for key in plan.scoring():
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


def test_ordered_report(tmp_path):
    """Reject missing headers, swapped events and delayed or double charges."""
    wet, score = _matrix()
    records = [
        dict(
            device="cuda:0",
            name="NVIDIA GeForce RTX 5060",
            wet_prefix=plan.WET,
            fixture=plan.FIXTURE,
            resample=plan.RESAMPLE,
            levels=LEVELS,
            reference=list(plan.reference()),
            scoring=list(plan.scoring()),
        )
    ]
    for row in wet:
        records.extend([dict(wet_attempt=row["key"]), dict(wet=row)])
    for row in score:
        n, draws, _, _, first = row["key"]
        counters = dict(
            prefix=plan.RESAMPLE,
            first=first,
            draws=draws,
            chunks=(6 + ceil(n / 4096)) * ceil(draws / 128),
            indices=(n + 768) * draws,
            inference=False,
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
    path = tmp_path / "ledger"

    def read(items):
        path.write_text("\n".join(map(json.dumps, items)))
        return timing.report(path, 100, 1)

    assert read(records) == plan.budget(wet, score, 100, 1)
    for altered in (
        records[1:],
        records[:1] + records[2:3] + records[1:2] + records[3:],
        records[:-1] + records[-2:],
        records[:-2] + records[-1:],
    ):
        with pytest.raises(ValueError):
            read(altered)
    counters["indices"] -= 1
    with pytest.raises(ValueError):
        read(records)
    counters["indices"] += 1
    records[-2]["score"]["finish"] += 0.1
    with pytest.raises(ValueError):
        read(records)
