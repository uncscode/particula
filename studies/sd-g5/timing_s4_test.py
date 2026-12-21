"""Offline tests of S4 pairing, accounting and ledger rejection."""

import numpy as np
import pytest
import timing_s4 as s4


def test_allocation():
    """Check all namespaces, order and geometry without building timed data."""
    plan = list(s4._plan())
    assert len(plan) == 16
    for k, case in enumerate(plan):
        assert case["k"] == k
        assert case["prefix"] == 0x53340000 + k
        assert case["start"] == 170_000_000 + k * 221343
        assert case["first"] == k * 8193
        assert case["draws"] <= 8193
        assert case["table"] == ("sparse", "dense")[k % 2]
        assert case["order"][:-2] == (["reference"] if k < 2 else [])
        assert sorted(case["order"][-2:]) == ["optimized", "packed"]
        if k % 2:
            assert case["order"][-2:] == plan[k - 1]["order"][-2:][::-1]
    for t in (0, 1):
        cases = plan[t::2]
        assert [c["draws"] for c in cases] == [
            257,
            1536,
            1536,
            1536,
            1681,
            1681,
            1681,
            8193,
        ]
        order = ["optimized", "packed"] if t == 0 else ["packed", "optimized"]
        assert [c["order"][-2] for c in cases] == order * 4
    assert s4.gpu.workspace_bytes(s4.COUNTS, 128, 4096, 1201) == 260_771_328


@pytest.mark.parametrize("table", ["sparse", "dense"])
def test_support(table):
    """The sparse table imposes the intended positions in every group."""
    start = 179_000_000 if table == "sparse" else 179_100_000
    samples = s4._samples(table, start, 0x53340063, [257] * 7)
    for i, sample in enumerate(samples):
        assert sample.validate(i) == 257
        x = sample.values
        assert not np.array_equal(x[0], x[256])
        zeros = np.flatnonzero(~x[:, 0].any(0))
        sparse = table == "sparse"
        assert zeros.tolist() == ([14, 26, 27, 29, 30] if sparse else [])
        for variant in range(1, 4):
            changed = np.flatnonzero((x[:, variant] != x[:, 0]).any(0))
            assert changed.tolist() == (
                [1, 2, 4, 5, 6, 7, 11, 18] if sparse else list(range(32))
            )


@pytest.mark.parametrize(
    ("table", "mode", "grids"),
    [
        ("dense", "packed", 33),
        ("sparse", "packed", 24),
        ("sparse", "optimized", 60),
        ("dense", "reference", 60),
    ],
)
def test_receipts(table, mode, grids):
    """Time from the end of setup and reject even one wrong count or clock."""
    case = dict(table=table, draws=257)
    checks = [([0, 0, 0, 7, 7, 1, 0, 0, 0], 1)]
    if mode != "reference":
        checks.append((([33, 33] if mode == "packed" else [0, 7]) + [0] * 7, 3))
    checks.extend([([grids] * 3 + [0, 0, 1, 1, 0, 0], t) for t in (7, 12, 15)])
    checks.append(([0] * 7 + [1, 0], 20))
    assert s4._tiles(case, mode, checks, 21) == [
        6 if mode == "reference" else 4,
        5,
        3,
    ]
    for bad in (checks[:-1], checks + [checks[-1]], checks[:1] + checks):
        with pytest.raises(ValueError):
            s4._tiles(case, mode, bad, 21)
    with pytest.raises(ValueError):
        s4._tiles(case, mode, checks, 20)
    for counts, _ in checks:
        counts[0] += 1
        with pytest.raises(ValueError):
            s4._tiles(case, mode, checks, 21)
        counts[0] -= 1


def test_prediction():
    """Separate maxima, equality at the limit and two independent misses."""
    rows = []
    for fixed, fill, later in [(8, 1, 1), (1, 3, 1), (1, 1, 4)]:
        tiles = [fill] * 10 + [later, 1]
        rows.append(dict(draws=1536, tiles=tiles, total=fixed + sum(tiles)))
    rows.extend(dict(draws=1681, total=81, k=k) for k in (8, 10, 12))
    rows.append(dict(draws=8193, total=387, k=14))
    result = s4._predict(rows)
    assert result == dict(
        fixed=8,
        fill=30,
        later=4,
        check=81,
        sustained=387,
        misses=[],
        scenario=1.5 * (38 + 279991 * 4),
    )
    for i in (4, 6):
        rows[i]["total"] += 1
        result = s4._predict(rows)
        assert result["scenario"] is None
        assert result["misses"] == ([10] if i == 4 else [10, 14])
    with pytest.raises(ValueError):
        s4._predict(rows[:-1])


def test_no_partial_replay(tmp_path):
    """A partial run cannot give a prediction."""
    with pytest.raises(ValueError, match="Unfinished"):
        s4._replay(tmp_path)
