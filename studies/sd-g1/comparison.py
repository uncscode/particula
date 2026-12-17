"""Run the frozen, amended matrix and record compact reproducible evidence."""
# ruff: noqa: S101  -- opt-in pytest assertions

from math import fsum, sqrt
from statistics import median, stdev
from time import perf_counter, process_time

import numpy as np
from controls import (
    BACKENDS,
    digest,
    emit,
    fuchs,
    pinned,
    resources,
    same,
    scalar,
    state_arrays,
)
from individuals import Observed, native, sampled
from matched import MASS, Clock, advance, box, sd

K = fuchs(scalar(1e-8, MASS), scalar(1e-8, MASS))


def summary(x, n, initial):
    """Weighted means, material closure and active count after one step."""
    w = x.population[0]
    after = sd._inventory(x)
    fraction = after.species / initial.species - 1
    drift = after.volume / initial.volume - 1
    assert max(abs(drift), *abs(fraction)) <= 2e-12
    assert after.charge == initial.charge
    mixed = (x.masses[0] > 0).all(axis=1)
    return dict(
        loss=n - after.members,
        records=np.count_nonzero(w),
        ess=after.members**2 / np.sum(w * w),
        mean_nm=1e9 * fsum(w * x.radii[0]) / after.members,
        mixed=fsum(w[mixed]) / after.members,
        drift=[*fraction, drift],
    )


def trial(n, steps, rep, w, arm):
    """Time one independent run, retaining detached outputs for parity."""
    cpu = process_time()
    clock = Clock()
    stream = {"native": 101, "sampled": 102}.get(arm, w)
    seed = [71603, n, steps, rep, stream]
    generator = Observed if arm == "native" else np.random.Generator
    rng = generator(np.random.PCG64(seed))
    x = box(np.full(n // w, w), n / 1e13)
    initial = before = sd._inventory(x)
    assert initial.members == n and x.volume[0] == n / 1e13
    np.testing.assert_allclose(
        initial.species, np.full(2, n // 2 * MASS), rtol=2e-15, atol=0
    )
    h = 4.0 / steps
    logs = []
    passes = []
    clock.mark("setup")
    for _ in range(steps):
        if arm in BACKENDS:
            out = advance(x, h, rng, arm, clock)
            passes.append(out)
            x = out.state
            info = dict(
                trials=len(out.pairs),
                accepted=np.count_nonzero(out.data[:, 2]),
                pmax=out.data[:, 1].max(),
                bound=out.bound,
            )
        elif arm == "pinned":
            ref = pinned(x, h, rng)
            x = ref.particle
            d = ref.diagnostics
            info = dict(
                trials=d.candidates,
                accepted=d.accepted,
                pmax=d.max_probability,
                bound=d.probability_bound,
            )
            clock.mark("proposal")
        else:
            info = (native if arm == "native" else sampled)(x, h, rng)
            clock.mark("individual")
        after = sd._inventory(x)
        loss = before.members - after.members
        sd._check_conservation(before, after, loss)
        if w == 1:
            assert np.all((x.population == 0) | (x.population == 1))
            assert (
                loss <= info["accepted"]
                if arm == "native"
                else loss == info["accepted"]
            )
        logs.append(dict(**info, loss=loss))
        before = after
        clock.mark("checks")
    metrics = summary(x, n, initial)
    assert (
        metrics["loss"] >= 0.01 * n and sum(d["accepted"] for d in logs) >= 10
    )
    clock.mark("checks")
    elapsed = perf_counter() - clock.start
    cpu = process_time() - cpu
    emit(
        seed=seed,
        arm=arm,
        w=w,
        N=n,
        steps=steps,
        rep=rep,
        phases=clock,
        seconds=elapsed,
        cpu_s=cpu,
        passes=logs,
        **metrics,
        internal_per_s=n * (w - 1) * K / (2 * x.volume[0]),
        schedules=[digest(p.pairs, p.tickets) for p in passes],
        final=digest(*state_arrays(x)),
    )
    return x, passes, elapsed, metrics["loss"]


def parity(runs, n, w):
    """Compare every paired trajectory and the pinned final state."""
    ref, expected, _, _ = runs["numpy"]
    if "pinned" in runs:
        same(ref, runs["pinned"][0])
    errors = []
    for backend in BACKENDS[1:]:
        for a, b in zip(expected, runs[backend][1], strict=True):
            np.testing.assert_array_equal(a.pairs, b.pairs)
            np.testing.assert_array_equal(a.tickets, b.tickets)
            mismatch = np.flatnonzero(a.data[:, 2] != b.data[:, 2])
            if len(mismatch):
                i = mismatch[0]
                emit(
                    mismatch=backend,
                    count=len(mismatch),
                    pair=a.pairs[i].tolist(),
                    u=a.tickets[i],
                    numpy=a.data[i].tolist(),
                    other=b.data[i].tolist(),
                )
                raise AssertionError("different transfer")
            np.testing.assert_allclose(
                a.data[:, :2], b.data[:, :2], rtol=2e-14, atol=0
            )
            same(a.state, b.state)
            errors.append(
                np.max(abs(a.data[:, :2] / b.data[:, :2] - 1), axis=0)
            )
    first = expected[0]
    np.testing.assert_allclose(first.data[:, 0], K, rtol=2e-14, atol=0)
    emit(N=n, w=w, max_relative=np.max(errors, axis=0).tolist())


def moment(n, w, losses, name):
    """Check the frozen-step binomial mean using the analytical SE."""
    slots = n // w
    p = (slots - 1) * w * K * 4 / (n / 1e13)
    mean = slots * w * p / 2
    sd_loss = w * sqrt(slots * p * (1 - p) / 2)
    delta = abs(float(np.mean(losses)) - mean)
    se = sd_loss / sqrt(len(losses))
    emit(
        moment=name,
        N=n,
        w=w,
        p=p,
        mean=mean,
        sd=sd_loss,
        observed=np.mean(losses),
        observed_sd=stdev(losses),
        se=se,
        z=delta / se if se else None,
    )
    assert delta <= 5 * se


def cohort(n, steps, reps):
    """Run all fixed streams and rotate the matched backend order."""
    resources(n)
    losses = {10: [], 1: [], "sampled": []}
    costs = []
    for rep in range(reps):
        price = 0.0
        for w in (10, 1):
            order = list(BACKENDS)
            offset = rep % len(order)
            order = order[offset:] + order[:offset]
            if n == 20000:
                order.append("pinned")
            runs = {a: trial(n, steps, rep, w, a) for a in order}
            parity(runs, n, w)
            losses[w].append(runs["numpy"][3])
            price += sum(row[2] for row in runs.values())
            del runs
        for name in ("sampled", "native"):
            _, _, elapsed, loss = trial(n, steps, rep, 1, name)
            price += elapsed
            if name == "sampled":
                losses[name].append(loss)
        costs.append(price)
    if steps == 1:
        for key, values in losses.items():
            moment(n, 1 if key == "sampled" else key, values, str(key))
    resources(n)
    return median(costs)


def compare(start):
    """Apply the amended scope and price rule after the small matrix."""
    price = cohort(20000, 1, 16)
    cohort(20000, 2, 16)
    forecast = 50 * 4 * price
    remaining = 400 - (perf_counter() - start)
    allowed = forecast < 60 and remaining > 120
    emit(optional=allowed, estimated_s=forecast, remaining_job_s=remaining)
    if allowed:
        cohort(1000000, 1, 4)
