"""Opt-in G2a controls only. Launch with bounded.py from the repository root."""
# ruff: noqa: S101 -- explicit opt-in controls, require assertions enabled

import math
import resource
from collections import Counter
from itertools import combinations
from pathlib import Path
from time import perf_counter, process_time

import controls
import matched
import numpy as np
import particula
import warp as wp
from finite_box import (
    A,
    B,
    channels,
    inventory,
    kernel,
    merge,
    select,
    simulate,
)
from observables import NAMES, grouped, individual
from paths import feasibility
from power import require_discrimination
from sensitivity import arithmetic, challenge

emit = controls.emit


def dense():
    """Compare aggregated hazards with direct labeled-pair enumeration."""
    types = [A, A, B, B, (1, 1), (1, 1), (4, 2), (11, 0), (0, 7)]
    for ratio in (2, 3):
        expected = Counter()
        vol = 3.5e-12
        for x, y in combinations(types, 2):
            props = []
            for a, b in (x, y):
                size = a + b * ratio
                props.append(
                    controls.scalar(1e-8 * size ** (1 / 3), size * matched.MASS)
                )
            expected[x, y] += controls.fuchs(*props) / vol
        options = channels(Counter(types), ratio, vol)
        assert len(options) == len(expected)
        for x, y, hazard in options:
            assert math.isclose(hazard, expected[x, y], rel_tol=2e-14)
    emit(dense_pairs=len(types) * (len(types) - 1), rates="ok")


def scripted():
    """Force each categorical boundary and two non-grid event times."""
    ab = (1, 1)
    start = Counter({A: 2, B: 1, ab: 1})
    odds = {(1, 1): 1, (1, 3): 2, (1, 4): 3, (3, 4): 5}

    def rate(i, j):
        return odds[i, j]

    rows = channels(start, 3, 1, rate)
    assert [p for _, _, p in rows] == [1, 4, 6, 5]
    outcomes = [
        Counter({(2, 0): 1, B: 1, ab: 1}),
        Counter({A: 1, ab: 2}),
        Counter({A: 1, B: 1, (2, 1): 1}),
        Counter({A: 2, (1, 2): 1}),
    ]
    for lo, hi, result in zip(
        (0, 1, 5, 11), (1, 5, 11, 16), outcomes, strict=True
    ):
        for ticket in (lo, math.nextafter(hi, 0)):
            state = start.copy()
            merge(state, *select(rows, ticket))
            assert state == result

    class Script:
        waits = iter([0.75, 0.5])

        def exponential(self, scale):
            assert scale > 0
            return next(self.waits)

        def random(self):
            return 0.5

    snapshots = simulate({A: 3}, 3, 1, (0.5, 0.75, 1.0, 1.25, 1.5), Script())
    assert snapshots == [
        Counter({A: 3}),
        Counter({A: 1, (2, 0): 1}),
        Counter({A: 1, (2, 0): 1}),
        Counter({(3, 0): 1}),
        Counter({(3, 0): 1}),
    ]
    emit(scripted_weights=[1, 4, 6, 5], clocks=[s.total() for s in snapshots])


def distributions():
    """Test two- and three-particle laws and distinct first channels."""
    draws = 8192
    rng = np.random.default_rng(0x47324101)
    vol = kernel(1, 1)
    t = 0.6
    a, b = 3.0, kernel(1, 2) / vol
    three = math.exp(-a * t)
    two = a * (math.exp(-b * t) - three) / (a - b)
    for n, law in (
        (2, [1 - math.exp(-t), math.exp(-t)]),
        (3, [1 - two - three, two, three]),
    ):
        counts = Counter(
            simulate({A: n}, 3, vol, (t,), rng)[0].total() for _ in range(draws)
        )
        scores = [
            (counts[i + 1] - draws * p) / math.sqrt(draws * p * (1 - p))
            for i, p in enumerate(law)
        ]
        assert max(map(abs, scores)) < 5
        emit(tiny=n, samples=draws, z=scores)
    # At the 2-member clock the exact survival test must reject doubled time.
    p = math.exp(-t)
    bad = sum(
        simulate({A: 2}, 3, vol, (2 * t,), rng)[0].total() == 2
        for _ in range(draws)
    )
    assert abs(bad - draws * p) > 5 * math.sqrt(draws * p * (1 - p))
    rows = channels(Counter({A: 2, B: 1}), 3, vol)
    target = vol / (vol + 2 * kernel(1, 3))
    total = sum(row[2] for row in rows)
    seen = sum(select(rows, u * total) == (A, A) for u in rng.random(draws))
    z = (seen - draws * target) / math.sqrt(draws * target * (1 - target))
    assert abs(z) < 5
    emit(wrong_clock_rejected=True, selection_z=z)


def composition():
    """Isolate the material-swap blind spot in the former overflow bin."""
    left = Counter({(1, 1): 2, (4, 0): 2})
    right = Counter({(3, 0): 2, (2, 1): 2})
    assert inventory(left) == inventory(right)
    x, y = (individual(state, 2) for state in (left, right))
    np.testing.assert_allclose(x[:14], y[:14], rtol=2e-15, atol=0)
    assert x[NAMES.index("B_15.0")] == 1 and y[NAMES.index("B_15.0")] == 0
    for state in (left, right, Counter({(1, 5): 1, (2, 9): 2, (18, 1): 1})):
        mass = np.array(list(state)) * [matched.MASS, 2 * matched.MASS]
        source = matched.box(list(state.values()), 1e-12, masses=mass)
        np.testing.assert_allclose(
            grouped(source, matched.MASS, 2),
            individual(state, 2),
            rtol=2e-14,
            atol=0,
        )
    emit(swap="detected", edge_nm=15, fields=len(x))


def trajectory(device):
    """Time an independent manufactured workload with a fresh matched stream."""
    start = perf_counter()
    rng = np.random.default_rng(0x47324102)
    state = matched.box(np.full(2048, 3), 6144 / 8e12)
    state.masses[0, 1::2, 1] *= 3
    initial = matched.validate(state)
    trace = []
    for step in range(8):
        out = matched.advance(state, 0.25, rng, device, matched.Clock())
        state = out.state
        k, p, transfer = out.data.T
        trace.append(
            (
                controls.digest(
                    out.pairs,
                    out.tickets,
                    transfer,
                    *controls.state_arrays(state),
                ),
                k,
                p,
            )
        )
        if step in (3, 7):
            obs = grouped(state, matched.MASS, 3)
            assert np.isfinite(obs).all()
    final = matched.validate(state)
    np.testing.assert_allclose(
        final.species, initial.species, rtol=2e-12, atol=0
    )
    assert 0 < final.members < initial.members
    if device == "cuda:0":
        wp.synchronize_device(device)
    emit(
        backend=device,
        manufactured=6144,
        slots=2048,
        passes=len(trace),
        loss=initial.members - final.members,
        elapsed=perf_counter() - start,
        final=trace[-1][0],
    )
    return trace


def main():
    """Run checks sequentially with no fallback or scoring."""
    if (
        not __debug__
        or Path(particula.__file__).resolve().parent != Path.cwd() / "particula"
    ):
        raise RuntimeError("wrong interpreter or import")
    wp.init()
    gpu = wp.get_device("cuda:0")
    assert gpu.is_cuda
    wp.set_mempool_enabled(gpu, False)
    emit(device=gpu.name, warp=wp.__version__, numpy=np.__version__)
    controls.resources(6144)
    dense()
    arithmetic()
    scripted()
    composition()
    distributions()
    start = perf_counter()
    paths = simulate(
        {A: 3072, B: 3072},
        3,
        6144 / 8e12,
        (1.0, 2.0),
        np.random.default_rng(0x47324103),
    )
    assert all(inventory(x) == (3072, 3072) for x in paths)
    emit(
        finite_manufactured=6144,
        elapsed=perf_counter() - start,
        sizes=[x.total() for x in paths],
    )
    baseline = trajectory("numpy")
    for backend in ("cpu", "cuda:0"):
        other = trajectory(backend)
        for x, y in zip(baseline, other, strict=True):
            assert x[0] == y[0]
            np.testing.assert_allclose(x[1:], y[1:], rtol=2e-14, atol=0)
    warm = trajectory("cuda:0")
    assert [x[0] for x in warm] == [x[0] for x in baseline]
    challenge()
    require_discrimination(emit)
    feasibility(emit)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert peak < 4 * 2**20
    emit(complete=True, cpu=process_time(), peak_KiB=peak)


if __name__ == "__main__":
    main()
