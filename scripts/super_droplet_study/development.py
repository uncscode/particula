"""Fixed, development-only CPU experiment. No qualification seed interface."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from particula.dynamics.coagulation.particle_resolved_step import (
    _super_droplet as sd,
)
from particula.particles.particle_data_initialization import (
    create_resolved_particle_data,
)
from scripts.super_droplet_study import reference as ref

CEILINGS = (0.1, 0.25, 0.5, 1.0)
STEPS = {"constant": (10, 4, 2, 1), "golovin": (32, 13, 7, 4)}
SEEDS = range(121600, 121632)
SLOTS = 2048
MAX_PASSES = 256


def initial(slots):
    """Split the same 512 equiprobable exponential groups in a 1 m³ box."""
    # Integral of -log(u) from zero to u, including the open tail.
    u = np.arange(513) / 512
    integral = u.copy()
    integral[1:] *= 1 - np.log(u[1:])
    y = np.repeat(np.diff(integral) * 512, slots // 512)
    if len(y) != slots or ref.N0 % slots:
        raise ValueError("inexact allocation")
    return create_resolved_particle_data(
        masses=y * (1000 * ref.X0),
        density=1000.0,
        volume=1.0,
        population=np.full(slots, ref.N0 // slots),
        charge=0.0,
    )


def inventory(box):
    """Hash the actual binary64 inputs in fixed field order."""
    digest = hashlib.sha256()
    for array in (
        box.masses,
        box.density,
        box.population,
        box.charge,
        box.volume,
    ):
        digest.update(array.astype("<f8").tobytes())
    return digest.hexdigest()


def observe(box):
    """Allocate edge ties to the lower bin, retaining all four moments."""
    y = box.masses[0, :, 0] / (1000 * ref.X0)
    indices = np.searchsorted(ref.EDGES[1:], y)
    return np.array(
        [
            np.bincount(
                indices,
                weights=box.population[0] * y**p,
                minlength=len(ref.EDGES) - 1,
            )
            / ref.N0
            for p in ref.POWERS
        ]
    )


def omitted(law, w, y):
    """Internal share of the finite unordered rate including the diagonal."""
    if w.sum() <= 1:
        return None
    weight = w if law == "constant" else w * y
    return float(weight @ (w - 1) / (weight.sum() * (w.sum() - 1)))


def propose(box, rng, law, h, ceiling):
    """Recompute a conservative certificate and call the actual private pass."""
    y = box.masses[0, :, 0] / (1000 * ref.X0)

    def kernel(i, j):
        if law == "constant":
            return np.full(len(i), ref.K)
        return ref.K * (y[i] + y[j])

    bound = ref.K if law == "constant" else ref.K * (2 * y.max())
    return sd._propose(
        box,
        rng=rng,
        temperature=298.15,
        pressure=101325.0,
        kernel=kernel,
        kernel_bound=bound,
        h=h,
        ceiling=ceiling,
    )


def trajectory(start, seed, law, steps, ceiling):
    """Record the first failure, retaining completed work as diagnostics."""
    rng = np.random.Generator(np.random.PCG64(seed))
    h = ref.TARGETS[law] / ref.CLOCK / steps
    box = start
    row = dict(seed=seed, done=0, splits=0, max_bound=0.0, peak_drift=0.0)
    for step in range(steps):
        if step >= MAX_PASSES:
            row["failure"] = "work cap"
            return row
        try:
            result = propose(box, rng, law, h, ceiling)
        except (ValueError, ArithmeticError) as exc:
            row["failure"] = str(exc)
            return row
        d = result.diagnostics
        box = result.particle
        w = box.population[0]
        y = box.masses[0, :, 0] / (1000 * ref.X0)
        drift = abs(w @ y / ref.N0 - 1)
        row.update(
            done=step + 1,
            splits=row["splits"] + d.splits,
            max_bound=max(row["max_bound"], d.probability_bound),
            peak_drift=max(row["peak_drift"], float(drift)),
        )
        if (
            d.deficit
            or d.members - d.represented_loss != w.sum()
            or not drift <= 2e-12
            or box.charge.any()
        ):
            row["failure"] = "inventory or deficit"
            return row
    row.update(
        bins=observe(box).tolist(),
        omitted=omitted(law, w, y),
        active=int(np.count_nonzero(w)),
        maximum=int(w.max()),
        effective=float(w.sum() ** 2 / (w @ w)),
    )
    return row


def designs():
    """Yield all candidates then two fixed-inventory resolution controls."""
    for law, steps in STEPS.items():
        for c, count in zip(CEILINGS, steps, strict=True):
            for level in range(4):
                yield law, SLOTS, c, count * 2**level
        for slots in (512, 4096):
            yield law, slots, 1.0, steps[-1] * 8


def interval(samples):
    """Simultaneous centered max-t bands, resampling whole seed blocks."""
    center = samples.mean(axis=0)
    se = samples.std(axis=0, ddof=1) / np.sqrt(len(samples))
    rng = np.random.Generator(np.random.PCG64(121700))
    weights = rng.multinomial(
        len(samples), np.full(len(samples), 1 / len(samples)), size=4096
    )
    residual = (samples - center) / np.where(se > 0, se, 1)
    maxima = np.abs(weights @ residual / len(samples)).max(axis=1)
    return center, se, float(np.quantile(maxima, 0.95, method="higher"))


def summarize(rows, reference):
    """Keep every rejection and exclude the whole affected design."""
    failures = Counter(
        r["failure"].split(", maximum h")[0] for r in rows if "failure" in r
    )
    summary = dict(
        failures=dict(failures),
        passes=sum(r["done"] for r in rows),
        max_bound=max(r["max_bound"] for r in rows),
        drift=max(r["peak_drift"] for r in rows),
    )
    if failures:
        return summary, None
    bins = np.array([r["bins"] for r in rows])
    summary.update(
        mean_bins=bins.mean(axis=0).tolist(),
        omitted=float(np.mean([r["omitted"] for r in rows])),
        min_effective=min(r["effective"] for r in rows),
    )
    return summary, np.array([ref.errors(b, reference) for b in bins])


def evaluate(cells, samples):
    """Contrast each admitted level with its reference and finest trajectory."""
    tests = {}
    last = {
        (r["law"], r["ceiling"]): i
        for i, r in enumerate(cells)
        if r["slots"] == SLOTS
    }
    for i, values in enumerate(samples):
        if values is None:
            continue
        tests[i, "absolute"] = values
        row = cells[i]
        target = last[row["law"], row["ceiling"]]
        if row["slots"] == SLOTS and i != target:
            finest = samples[target]
            if finest is not None:
                tests[i, "time"] = values - finest
    if not tests:
        return None
    means, errors, critical = interval(np.hstack(list(tests.values())))
    for key, mean, se in zip(
        tests,
        np.split(means, len(tests)),
        np.split(errors, len(tests)),
        strict=True,
    ):
        index, name = key
        upper = np.abs(mean) + critical * se
        cells[index][name] = dict(
            mean=mean.tolist(), se=se.tolist(), worst=float(upper.max())
        )
    return critical


def choose(cells):
    """Require admission throughout and agreement even at the proposed step."""
    survivors = []
    for c in CEILINGS:
        group = [r for r in cells if r["ceiling"] == c and r["slots"] == SLOTS]
        if len(group) == 8 and all(
            not r["failures"]
            and r["absolute"]["worst"] <= 1
            and r.get("time", {"worst": 0})["worst"] <= 1
            for r in group
        ):
            survivors.append(c)
    return max(survivors, default=None)


def run(output):
    """Write raw trajectories separately from deterministic compact evidence."""
    output.mkdir(parents=True, exist_ok=True)
    reference = {k: ref.verify(k, t) for k, t in ref.TARGETS.items()}
    initial_bins = observe(initial(SLOTS))
    for law in reference:
        if np.max(np.abs(ref.errors(initial_bins, ref.verify(law, 0)))) > 1:
            raise ValueError("initialization outside budget")
    cells, samples = [], []
    with (output / "trajectories.jsonl").open("x") as raw:
        for law, slots, ceiling, steps in designs():
            start = initial(slots)
            design = dict(
                law=law,
                slots=slots,
                ceiling=ceiling,
                steps=steps,
                h=ref.TARGETS[law] / ref.CLOCK / steps,
            )
            rows = []
            for seed in SEEDS:
                row = trajectory(start, seed, law, steps, ceiling)
                print(json.dumps(design | row, allow_nan=False), file=raw)
                rows.append(row)
            summary, values = summarize(rows, reference[law])
            print(design, summary["failures"], flush=True)
            cells.append(design | summary)
            samples.append(values)
    critical = evaluate(cells, samples)
    report = dict(
        reference={k: v.tolist() for k, v in reference.items()},
        initial=initial_bins.tolist(),
        critical=critical,
        cells=cells,
        selected=choose(cells),
    )
    (output / "results.json").write_text(
        json.dumps(report, allow_nan=False, indent=1) + "\n"
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
