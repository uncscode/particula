"""Time complete dry batches and audit the measured outputs off the clock."""

import csv
import json
import resource
import subprocess  # noqa: S404
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import dry_checks
import dry_collect as collector
import dry_score
import numpy as np
import observables
import paired
import time_paths
from dry_checks import CLOCKS, MEMBERS, fingerprint, require
from dry_collect import _git, _write

BACKENDS = ("numpy", "cuda")
FIELDS = ("population", "masses", "charge", "density", "volume")


def schedule():
    """Reserve streams even for startup and warm-up."""
    arms = dry_score.g2.FINE
    # Earlier pilots, profiling and optimization IDs are below 21M.
    reserved = set(range(23000000, 23000008))
    for design in (
        paired.DESIGN,
        collector._design("replay"),
        collector._design("smoke"),
    ):
        reserved.update(i for paths in design.values() for i in paths)
    for r in range(6):
        indices = range(1 if r == 0 else len(arms))
        for j in reversed(indices) if r in (3, 5) else indices:
            start = 26000000 + 1000 * j + 8 * r
            ids = tuple(range(start, start + 8))
            require(
                start >= 26000000 and reserved.isdisjoint(ids), "reused stream"
            )
            reserved.update(ids)
            order = BACKENDS if (j + r) % 2 == 0 else BACKENDS[::-1]
            yield r, arms[j], ids, order


def _sources():
    sources = paired._sources()
    paths = [
        f"studies/sd-resident/{name}"
        for name in ("dry_cost.py", "cost.sh", "cost.md")
    ]
    objects = _git("rev-parse", *(f"HEAD:{path}" for path in paths))
    require(
        sources["paired_objects"]["paired.py"]
        == "7cbf6bbcdf10bb3bc0e18a40b5edcf255413ad0f"
        and Path(__file__).resolve() == collector.ROOT / paths[0]
        and not _git("status", "--porcelain", "-uall")
        and objects == _git("hash-object", "--no-filters", "--", *paths),
        "modified study or checkout",
    )
    sources["cost"] = dict(zip(paths, objects.splitlines(), strict=True))
    return sources


def _numpy(boxes, ids, passes, records):
    from particula.dynamics.coagulation.particle_resolved_step import (
        _brownian_window as model,
    )

    for box, path in zip(boxes, ids, strict=True):
        current = model._start(
            box,
            box_id=path,
            backend="numpy",
            sampler="pcg64",
            time_step=40 / passes,
            temperature=293.0,
            pressure=101325.0,
        )
        events = loss = 0
        for step in range(1, passes + 1):
            (result,) = model._advance((current,))
            current = result.window
            transfer = result.data[:, 2]
            events += int(np.count_nonzero(transfer))
            loss += int(transfer.sum())
            if step in (passes // 2, passes):
                records.append(
                    (
                        current.snapshot(),
                        current,
                        events,
                        loss,
                        json.loads(current.stream),
                    )
                )


def _cuda(boxes, ids, passes, records):
    wp, resident = collector._backend()
    with resident.open_resident_batch(
        boxes, box_ids=ids, time_step=40 / passes, algorithm_mode="optimized"
    ) as batch:
        for advance in (batch.advance_to_midpoint, batch.advance_to_end):
            statuses = advance()
            states = batch.snapshots()
            streams = batch.pcg64_states()
            for state, status, rng in zip(
                states, statuses, streams, strict=True
            ):
                records.append(
                    (state, status, status.total_events, status.total_loss, rng)
                )
    wp.synchronize_device(collector.DEVICE)


def _save(prefix, backend, result, records, reductions):
    """Retain returned boundaries even when a later operation failed."""
    arrays = {}
    rows = []
    for i, (state, owner, events, loss, rng) in enumerate(records):
        for field in FIELDS:
            arrays[f"{i}_{field}"] = getattr(state, field)
        if backend == "numpy":
            status = dict(
                **owner.totals._asdict(),
                backend=owner.backend,
                identity=owner.identity,
                box_id=owner.box_id,
                weight=owner.weight,
                passes=owner.passes,
                completed=owner.completed,
                time=owner.time,
            )
        else:
            status = asdict(owner)
        rows.append(
            dict(
                status=status,
                events=events,
                loss=loss,
                rng=rng,
                sha256=fingerprint(state),
                x=reductions[i].tolist() if i < len(reductions) else None,
            )
        )
    np.savez(prefix.with_suffix(".npz"), **arrays)
    with prefix.with_suffix(".json").open("x") as output:
        _write(output, **result, rows=rows)


def _initialize():
    runtime = collector._initialize()
    runtime["reference"] = "matched NumPy"
    return runtime


def _measure(directory, backend, arm, ids, cold_start=None):
    """Buffer snapshots in memory and keep evidence I/O outside the timer."""
    prefix = directory / f"{ids[0]}-{backend}"
    records, reductions = [], []
    result = dict(backend=backend, arm=arm, ids=ids)
    boxes = ()
    pause = 0
    start = cold_start if cold_start is not None else perf_counter_ns()
    try:
        if cold_start is not None:
            result["runtime"] = (
                _initialize()
                if backend == "cuda"
                else time_paths.initialize("numpy")
            )
        boxes, masses = zip(
            *(time_paths.fresh(arm[0]) for _ in ids), strict=True
        )
        before = perf_counter_ns()
        result["inputs"] = [fingerprint(box) for box in boxes]
        pause = perf_counter_ns() - before
        run = _numpy if backend == "numpy" else _cuda
        run(boxes, ids, arm[1], records)
        for state, *_ in records:
            reductions.append(observables.grouped(state, masses[0], 8))
    except BaseException as error:
        result["error"] = repr(error)
        raise
    finally:
        elapsed = perf_counter_ns() - start
        result.update(
            start_ns=start,
            elapsed_ns=elapsed,
            pause_ns=pause,
            time_ns=elapsed - pause,
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            after=[fingerprint(box) for box in boxes],
        )
        _save(prefix, backend, result, records, reductions)


def _read(directory, backend, arm, ids):
    prefix = directory / f"{ids[0]}-{backend}"
    result = json.loads(prefix.with_suffix(".json").read_text())
    rows = result.pop("rows")
    require(
        "error" not in result
        and result["backend"] == backend
        and result["arm"] == list(arm)
        and result["ids"] == list(ids)
        and len(rows) == 2 * len(ids)
        and result["inputs"] == result["after"]
        and result["time_ns"] > 0
        and result["time_ns"] + result["pause_ns"] == result["elapsed_ns"],
        "incomplete run, changed input or invalid clock",
    )
    with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as arrays:
        for i, row in enumerate(rows):
            state = SimpleNamespace(
                **{key: arrays[f"{i}_{key}"] for key in FIELDS}
            )
            require(row["sha256"] == fingerprint(state), "damaged snapshot")
            row["state"] = state
    return result, rows


def _boundary(arm, path, clock, cpu, gpu, mass, identities, status_type):
    status = status_type(**gpu["status"])
    totals = SimpleNamespace(**cpu["status"])
    require(
        (totals.box_id, totals.weight, totals.passes) == (path, *arm)
        and totals.backend == "numpy"
        and (totals.identity, status.identity) == identities
        and totals.completed * 40 == clock * arm[1]
        and totals.members == MEMBERS - cpu["loss"]
        and cpu["x"][0] == totals.members,
        "identity, order, schedule or NumPy debit",
    )
    check = dry_checks._snapshot(gpu["state"], status, arm, path, clock, mass)
    state = cpu["state"]
    drift = dry_checks._inventory(
        state.population[0], state.masses[0], mass, totals
    )
    baseline = paired._budget(cpu["status"])
    delta = paired._budget(gpu["status"]) - baseline
    gpu["relative"] = (delta / baseline).tolist()
    cpu["time"] = totals.time
    paired._compare(arm, path, clock, cpu, gpu, state, gpu["state"], gpu["rng"])
    require(cpu["rng"] == gpu["rng"], "full midpoint PCG64 state")
    return dict(
        numpy_drift=drift,
        cuda_drift=check["drift"],
        delta=delta.tolist(),
        relative=gpu["relative"],
    )


def _progression(first, last, weight):
    events = last["total_events"] - first["total_events"]
    loss = last["total_loss"] - first["total_loss"]
    require(
        0 < first["total_events"] < last["total_events"]
        and last["total_events"] >= 10
        and events <= loss <= weight * events
        and last["total_loss"] >= 0.01 * MEMBERS
        and first["rng_words_consumed"] < last["rng_words_consumed"],
        "insufficient activity or inconsistent progression",
    )


def _check(audit, arm, ids, cpu, gpu, mass, identities, status_type):
    """NumPy returns box-major records, CUDA returns clock-major records."""
    require(len(cpu) == len(gpu) == 2 * len(ids), "missing boundary")
    for i, path in enumerate(ids):
        for k, clock in enumerate(CLOCKS):
            left, right = cpu[2 * i + k], gpu[len(ids) * k + i]
            try:
                data = _boundary(
                    arm, path, clock, left, right, mass, identities, status_type
                )
                if clock == 40:
                    _progression(gpu[i]["status"], right["status"], arm[0])
                    dry_score.g2.fields(
                        np.array([[cpu[2 * i]["x"], left["x"]]]),
                        check_spread=False,
                    )
            except Exception as error:
                reason = f"{arm} ID {path} at {clock} s: {error}"
                raise ValueError(reason) from error
            _write(audit, path=path, clock=clock, **data)


def _account(gpu, size):
    """Count work once per box and requested device bytes once per batch."""
    require(len(gpu) == 2 * size, "incomplete batch")
    allocations = {row["status"]["allocated_bytes"] for row in gpu}
    require(len(allocations) == 1 and min(allocations) > 0, "allocation")
    data = dict(device_bytes=allocations.pop())
    for k, clock in enumerate(CLOCKS):
        statuses = [row["status"] for row in gpu[k * size : (k + 1) * size]]
        losses = [s["total_loss"] for s in statuses]
        data[f"events{clock}"] = sum(s["total_events"] for s in statuses)
        data[f"loss{clock}"] = sum(losses)
        data[f"loss_sq{clock}"] = sum(n * n for n in losses)
    return data


def _verify(directory, audit, case):
    from particula.dynamics.coagulation.particle_resolved_step import (
        _brownian_resident_window as resident,
    )
    from particula.dynamics.coagulation.particle_resolved_step import (
        _brownian_window as model,
    )

    r, arm, ids, order = case
    a, cpu = _read(directory, "numpy", arm, ids)
    b, gpu = _read(directory, "cuda", arm, ids)
    box, mass = time_paths.fresh(arm[0])
    require(a["inputs"] == b["inputs"] == [fingerprint(box)] * 8, "input")
    identities = (
        model._identity("pcg64", "numpy"),
        resident._resident_identity(4096, "optimized"),
    )
    _check(audit, arm, ids, cpu, gpu, mass, identities, resident.ResidentStatus)
    return dict(
        round=r,
        weight=arm[0],
        passes=arm[1],
        start_id=ids[0],
        first=order[0],
        numpy_ns=a["time_ns"],
        cuda_ns=b["time_ns"],
        numpy_rss_kib=a["rss_kib"],
        cuda_rss_kib=b["rss_kib"],
        **_account(gpu, len(ids)),
    )


def _pair(directory, audit, case):
    r, arm, ids, order = case
    for backend in order:
        _write(
            audit,
            attempt=backend,
            arm=arm,
            ids=ids,
            seeds=[paired._seed(arm, path) for path in ids],
        )
        if r == 0:
            cmd = [
                sys.executable,
                "-B",
                "-Werror",
                __file__,
                directory,
                backend,
            ]
            subprocess.run(  # noqa: S603
                [*cmd, str(perf_counter_ns())], check=True
            )
        else:
            _measure(directory, backend, arm, ids)
    return _verify(directory, audit, case)


def evaluate(directory):
    """Publish the compact table only after every timed pair passes."""
    with (directory / "audit.jsonl").open("x") as audit:
        try:
            sources = _sources()
            cold, *warm = schedule()
            _write(audit, sources=sources, design=[cold, *warm])
            rows = [_pair(directory, audit, cold)]
            _write(audit, runtime=_initialize())
            for case in warm:
                rows.append(_pair(directory, audit, case))
            require(_sources() == sources, "source drift")
            _write(
                audit,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        except BaseException as error:
            _write(audit, error=repr(error))
            raise
    with (directory / "costs.csv").open("x", newline="") as output:
        writer = csv.DictWriter(output, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    target = Path(sys.argv[1])
    if len(sys.argv) == 2:
        evaluate(target)
    else:
        _, setting, paths, _ = next(schedule())
        _measure(target, sys.argv[2], setting, paths, int(sys.argv[3]))
        _sources()
