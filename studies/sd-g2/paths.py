"""Matched GPU and finite-box trajectory reducers, independent RNG streams."""

from time import perf_counter, process_time

import matched
import numpy as np
import warp as wp
from finite_box import A, B, inventory, kernel, simulate
from observables import grouped, individual


def finite(n, ratio, density, horizon, rng):
    """Keep both clocks on one direct path."""
    initial = {A: n // 2, B: n // 2}
    snapshots = simulate(
        initial, ratio, n / density, (horizon / 2, horizon), rng
    )
    if any(inventory(s) != (n // 2, n // 2) for s in snapshots):
        raise ArithmeticError("lost material")
    loss = n - snapshots[-1].total()
    if loss < max(10, n * 0.01):
        raise ArithmeticError("inactive reference")
    return np.array([individual(s, ratio) for s in snapshots]), {"events": loss}


def omitted(x):
    """Compute the physical hazard missing from same-slot pairs in 1/s."""
    w = x.population[0]
    live = w > 1
    if not live.any():
        return 0.0
    sizes = np.rint(x.masses[0, live].sum(axis=1) / matched.MASS).astype(int)
    internal = np.bincount(sizes, weights=w[live] * (w[live] - 1) / 2)
    return (
        sum(
            internal[i] * kernel(int(i), int(i))
            for i in np.flatnonzero(internal)
        )
        / x.volume[0]
    )


def cuda(n, ratio, density, horizon, rng, weight, passes):
    """Advance a single box on device and track the realized regime."""
    if n % (2 * weight) or passes % 2 or passes < 2:
        raise ValueError("incompatible grouping or clocks")
    state = matched.box(np.full(n // weight, weight), n / density)
    state.masses[0, 1::2, 1] *= ratio
    initial = matched.validate(state)
    h = horizon / passes
    events = unequal = loss = 0
    bound = max_p = missing = 0.0
    largest = weight
    ess = n / weight
    snapshots = []
    for step in range(1, passes + 1):
        w = state.population[0]
        missing += omitted(state) * h
        out = matched.advance(state, h, rng, "cuda:0", matched.Clock())
        state = out.state
        bound = max(bound, out.bound)
        if len(out.data):
            max_p = max(max_p, out.data[:, 1].max())
            accepted = out.data[:, 2] > 0
            i, j = out.pairs[accepted].T
            events += len(i)
            unequal += int(np.count_nonzero(w[i] != w[j]))
            loss += int(out.data[:, 2].sum())
        live = state.population[0]
        largest = max(largest, int(live.max()))
        ess = min(ess, live.sum() ** 2 / (live @ live))
        if step in (passes // 2, passes):
            snapshots.append(grouped(state, matched.MASS, ratio))
    wp.synchronize_device("cuda:0")
    final = matched.validate(state)
    drift = max(
        np.max(abs(final.species / initial.species - 1)),
        abs(final.volume / initial.volume - 1),
    )
    if (
        loss != n - final.members
        or events < 10
        or loss < 0.01 * n
        or largest > weight
        or not (drift <= 2e-12 and 0 < max_p <= bound <= 0.25)
    ):
        raise ArithmeticError("failed trajectory checks")
    return np.array(snapshots), dict(
        events=events,
        unequal=unequal,
        loss=loss,
        bound=bound,
        max_p=max_p,
        largest=largest,
        min_ess=ess,
        drift=drift,
        active=int(np.count_nonzero(live)),
        omitted_exposure=missing,
    )


def feasibility(emit):
    """One measured workload on different inputs and seeds from the study."""
    for weight, passes in [(0, 0), (1, 16), (2, 32), (4, 64)]:
        start = perf_counter()
        cpu = process_time()
        args = (
            7680,
            7,
            8e12,
            40.0,
            np.random.default_rng([0x47324105, weight]),
        )
        obs, info = finite(*args) if not weight else cuda(*args, weight, passes)
        if not np.isfinite(obs).all():
            raise ArithmeticError("invalid observables")
        emit(
            development_weight=weight,
            passes=passes,
            elapsed=perf_counter() - start,
            cpu=process_time() - cpu,
            **info,
        )
