"""Check the four-hour estimate against expanded samples and older sizes."""

from math import ceil
from statistics import mean, stdev

import admission
import four_hour as f
import pytest
from candidate_cuda import LEVELS, ORDERS, VARIANTS
from feasibility import required


def _expand(values, counts):
    return [v for v, c in zip(values, counts, strict=True) for _ in range(c)]


def test_layout():
    """Cover the same six cells, variants and paths as the timing study."""
    cells = [(order, level) for order in ORDERS for level in LEVELS]
    assert f.VARIANTS == VARIANTS
    for table in (f.SHIFTS, f.UPTAKE, f.COST):
        assert list(table) == cells
    assert {sum(c) for c in f.SHIFTS.values()} == {807}
    assert sum(f.REFERENCE) == 2063


def test_sizes_match_direct_samples():
    """Reproduce each size from individual outcomes and the older formula."""
    survivors = _expand(range(1, 5), f.REFERENCE)
    quarter = 0.0025 * mean(survivors)
    scale, n = f.reference()
    assert scale == pytest.approx(mean(survivors), rel=1e-14)
    assert n == required(stdev(survivors), quarter, 896) == 393_904
    for cell, size, seconds in f.candidate(scale):
        change = _expand(range(-3, 3), f.SHIFTS[cell])
        assert size == required(stdev(change), quarter, 896)
        assert seconds == pytest.approx(
            ceil(size / 128) * sum(f.COST[cell]) / 1e9
        )


def test_pilot_recovers_previous_size():
    """Keep the original scenario distinct from the updated estimate."""
    scale, sd = f.moments((1, 2), (11, 21))
    assert scale == 1.65625
    assert f.paths(sd, 0.0025 * scale) == 220_575
    wet = {row[0]: row[2] for row in admission.scenarios()}
    assert f.budget(220_575, scale)[0] == pytest.approx(wet[220_575])


def test_both_scenarios_exceed_limit():
    """Reject before scoring even at the smaller original reference size."""
    scale, n = f.reference()
    for size, mean_count in ((n, scale), (220_575, 1.65625)):
        assert sum(f.budget(size, mean_count)) + f.OVERHEAD > f.LIMIT
    assert n > f.CAP
    assert all(size > f.CAP for _, size, _ in f.candidate(scale))


def test_growth_shift():
    """Separate resolved misses from cells at or inside the limit."""
    rows = {cell: (abs(x), half) for cell, x, half in f.growth()}
    resolved = {cell for cell, (x, half) in rows.items() if x - half > 1}
    inside = {cell for cell, (x, half) in rows.items() if x + half < 1}
    assert {("CG", 128), ("GC", 128)} <= resolved
    assert inside == {("GCG", 256)}
