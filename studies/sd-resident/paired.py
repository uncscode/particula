"""Compare dry NumPy paths with two-segment optimized resident CUDA runs."""

import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import dry_collect as collector
import dry_score
import numpy as np
import observables
import time_paths
from dry_checks import (
    CLOCKS,
    MEMBERS,
    TOL,
    _inventory,
    fingerprint,
    require,
    resident_path,
)
from dry_collect import _git, _write

DESIGN = {
    arm: tuple(range(25000000 + 1000 * j, 25000008 + 1000 * j))
    for j, arm in enumerate(dry_score.g2.FINE)
}


def _sources():
    sources = collector._sources("replay")
    objects = sources["collector_objects"]
    require(
        objects["dry_collect.py"] == "db2a94e6438be5a10b970c54980a9f5103a3ae0c"
        and objects["dry_checks.py"]
        == "89c8601b3b666f9519210efde26b106fa2ba8a4c",
        "unexpected collector or snapshot checks",
    )
    files = ("paired.py", "paired.md", "paired.sh")
    paths = [f"studies/sd-resident/{name}" for name in files]
    blobs = _git("rev-parse", *(f"HEAD:{path}" for path in paths))
    require(
        Path(__file__).resolve() == collector.ROOT / paths[0]
        and Path(collector.__file__).resolve()
        == Path(__file__).with_name("dry_collect.py").resolve()
        and not _git("status", "--porcelain", "-uall", "--", *paths)
        and blobs == _git("hash-object", "--no-filters", "--", *paths),
        "wrong or uncommitted study source",
    )
    sources["paired_objects"] = dict(
        zip(files, blobs.splitlines(), strict=True)
    )
    return sources


def _seed(arm, path):
    return [0x47324201, 2, *arm, path]


def _decisions(before, after, step):
    """Infer debits on disjoint pairs with an already matched schedule."""
    i, j = step.pairs.T
    change = before - after
    debit = change[i] + change[j]
    probability = step.data[:, 1]
    expected = np.where(
        step.tickets < probability, np.minimum(before[i], before[j]), 0
    )
    bad = np.flatnonzero(debit != expected)
    if bad.size:
        k = bad[0]
        raise ValueError(
            f"decision or transfer mismatch at pair {k} ({i[k]}, {j[k]}), "
            f"ticket={step.tickets[k]}, NumPy p={probability[k]}, "
            f"expected={expected[k]}, observed={debit[k]}"
        )
    require(np.array_equal(debit, step.data[:, 2]), "reported transfer")
    return int(np.count_nonzero(debit)), int(debit.sum())


def _numpy(box, mass, arm, path):
    """Check the G3 NumPy owner against a separate, ID-seeded generator."""
    from particula.dynamics.coagulation.particle_resolved_step import (
        _brownian_window as model,
    )

    weight, passes = arm
    dt = 40 / passes
    initial = fingerprint(box)
    current = model._start(
        box,
        box_id=path,
        backend="numpy",
        sampler="pcg64",
        time_step=dt,
        temperature=293.0,
        pressure=101325.0,
    )
    rng = np.random.Generator(np.random.PCG64(_seed(arm, path)))
    require(
        fingerprint(current.snapshot()) == initial
        and current.completed == 0
        and json.loads(current.stream) == rng.bit_generator.state,
        "NumPy initialization",
    )
    events = loss = 0
    before = box.population[0]
    for number in range(1, passes + 1):
        (step,) = model._advance((current,))
        current = step.window
        order = rng.permutation(np.flatnonzero(before))
        pairs = order[: 2 * (len(order) // 2)].reshape(-1, 2)
        tickets = rng.random(len(pairs))
        require(
            (current.box_id, current.weight, current.passes) == (path, *arm)
            and current.backend == "numpy"
            and current.completed == number
            and current.time == number * dt
            and np.array_equal(step.pairs, pairs)
            and np.array_equal(step.tickets, tickets)
            and json.loads(current.stream) == rng.bit_generator.state,
            f"NumPy path, clock or schedule at pass {number}",
        )
        after = np.frombuffer(current.counts, dtype=np.float64)
        try:
            hits, debit = _decisions(before, after, step)
        except ValueError as error:
            raise ValueError(f"pass {number}: {error}") from error
        events += hits
        loss += debit
        require(
            after.sum() == current.totals.members == MEMBERS - loss,
            f"NumPy count debit at pass {number}",
        )
        before = after
        if current.time in CLOCKS:
            state = current.snapshot()
            drift = _inventory(after, state.masses[0], mass, current.totals)
            yield (
                state,
                dict(
                    time=current.time,
                    events=events,
                    loss=loss,
                    rng=json.loads(current.stream),
                    drift=drift,
                    totals=current.totals._asdict(),
                    sha256=fingerprint(state),
                    x=observables.grouped(state, mass, 8).tolist(),
                ),
            )
    require(fingerprint(box) == initial, "NumPy caller input changed")
    require(events >= 10 and loss >= 0.01 * MEMBERS, "inactive NumPy path")


def _exact(name, cpu, gpu):
    """Locate the first unequal fp64 value, including signed zeros."""
    a, b = np.asarray(cpu), np.asarray(gpu)
    require(a.shape == b.shape and a.dtype == b.dtype == np.float64, name)
    bad = np.argwhere(a.view(np.uint64) != b.view(np.uint64))
    if len(bad):
        key = tuple(map(int, bad[0]))
        raise ValueError(
            f"{name}{key}: NumPy={a[key]}, CUDA={b[key]}, "
            f"CUDA - NumPy={b[key] - a[key]}"
        )


def _compare(arm, path, clock, cpu, gpu, state, snapshot, final_rng):
    """Check ordered state and exact shared reductions before status sums."""
    status = gpu["status"]
    require(cpu["time"] == clock == status["time"], "clock")
    for field in ("population", "masses", "charge", "volume", "density"):
        _exact(field, getattr(state, field), getattr(snapshot, field))
    _exact("observable", cpu["x"], gpu["x"])
    require(cpu["sha256"] == gpu["sha256"], "ordered payload")
    for field in ("events", "loss"):
        delta = status[f"total_{field}"] - cpu[field]
        require(delta == 0, f"{field} CUDA - NumPy={delta}")
    core = np.random.PCG64(_seed(arm, path))
    core.advance(status["rng_words_consumed"])
    require(core.state["state"] == cpu["rng"]["state"], "PCG64 cursor")
    if clock == 40:
        require(cpu["rng"] == final_rng, "full PCG64 state including cache")
    relative = np.asarray(gpu["relative"])
    require(np.all(np.abs(relative) <= TOL), "status inventory discrepancy")


def _budget(totals):
    return np.array([*totals["species"], totals["volume"]])


def _pair(audit, arm, path, box, mass, run, identity):
    try:
        values, checks = resident_path(run, arm, path, mass, identity)
    except Exception:
        _write(
            audit,
            rejected=path,
            midpoint=asdict(run.status_20s),
            end=asdict(run.status_40s),
            final_rng=run.pcg64_state_40s,
        )
        raise
    _write(audit, numpy_attempt=path, arm=arm, input_sha256=fingerprint(box))
    snapshots = run.snapshot_20s, run.snapshot_40s
    rows = list(_numpy(box, mass, arm, path))
    for clock, (state, cpu), snapshot, gpu, x in zip(
        CLOCKS, rows, snapshots, checks, values, strict=True
    ):
        baseline = _budget(cpu["totals"])
        delta = _budget(gpu["status"]) - baseline
        gpu.update(
            x=x.tolist(),
            delta=delta.tolist(),
            relative=(delta / baseline).tolist(),
        )
        final = run.pcg64_state_40s if clock == 40 else None
        _write(
            audit,
            path=path,
            arm=arm,
            clock=clock,
            numpy=cpu,
            cuda=gpu,
            final_rng=final,
            dx=(x - cpu["x"]).tolist(),
        )
        try:
            _compare(arm, path, clock, cpu, gpu, state, snapshot, final)
        except ValueError as error:
            raise ValueError(f"{clock} s: {error}") from error
    for data in (values, [row["x"] for _, row in rows]):
        dry_score.g2.fields(np.asarray(data)[None], check_spread=False)


def _batch(audit, arm, ids):
    wp, resident = collector._backend()
    weight, passes = arm
    boxes, masses = zip(*(time_paths.fresh(weight) for _ in ids), strict=True)
    initial = [fingerprint(box) for box in boxes]
    require(len(ids) == 8 and len(set(initial)) == 1, "batch inputs")
    _write(
        audit,
        cuda_attempt=ids,
        arm=arm,
        inputs=initial,
        seeds=[_seed(arm, path) for path in ids],
    )
    runs = resident.run_resident_batch(
        boxes,
        box_ids=ids,
        time_step=40 / passes,
        algorithm_mode="optimized",
    )
    wp.synchronize_device(collector.DEVICE)
    require(
        initial == [fingerprint(box) for box in boxes], "CUDA input changed"
    )
    identity = resident._resident_identity(4096, "optimized")
    for path, box, mass, run in zip(ids, boxes, masses, runs, strict=True):
        try:
            _pair(audit, arm, path, box, mass, run, identity)
        except Exception as error:
            raise ValueError(f"{arm} ID {path}: {error}") from error


def evaluate(directory):
    """Record attempts before work and seal only a complete evaluation."""
    journal = directory / "pairs.jsonl"
    with journal.open("x", encoding="utf-8") as audit:
        try:
            sources = _sources()
            _write(audit, sources=sources, design=list(DESIGN.items()))
            runtime = collector._initialize()
            runtime["reference"] = "matched NumPy"
            _write(audit, runtime=runtime)
            require(_sources() == sources, "sources changed at startup")
            for arm, ids in DESIGN.items():
                _batch(audit, arm, ids)
            require(_sources() == sources, "sources changed during run")
        except BaseException as error:
            _write(audit, error=repr(error))
            raise
    (directory / "sha256").write_text(
        hashlib.sha256(journal.read_bytes()).hexdigest() + "  pairs.jsonl\n"
    )


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
