"""One fixed analytical refinement of the private CPU sampler.

Use the original trajectory and continuum implementations unchanged.
The archived bootstrap maxima let the audit check the quantile and rebuild
the entire decision from paired observations without drawing again.
"""

import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import particula
import scipy
from scripts.super_droplet_study import audit
from scripts.super_droplet_study import development as dev
from scripts.super_droplet_study import reference as ref

ROOT = Path(__file__).resolve().parents[2]
GUARD = 0.25
LEVELS = (32, 64, 128, 256)
SEEDS = range(122100, 122612)
DRAWS = 4096
RAW = "trajectories.jsonl"


def designs():
    """Keep the four resolution diagnostics separate from time refinement."""
    for law, endpoint in ref.TARGETS.items():
        for slots in (2048, 512, 4096):
            for steps in LEVELS if slots == 2048 else (256,):
                yield dict(
                    law=law,
                    slots=slots,
                    ceiling=GUARD,
                    steps=steps,
                    h=endpoint / ref.CLOCK / steps,
                )


def preflight():
    """Require the pinned CPU environment and the verified starting states."""
    versions = {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    lock = Path(__file__).with_name("refinement-environment.json")
    if versions != json.loads(lock.read_text()) or (
        Path(particula.__file__).resolve() != ROOT / "particula/__init__.py"
    ):
        raise ValueError("wrong environment or checkout")
    audit.verify_inventories()
    for law in ref.TARGETS:
        ref.verify(law, ref.TARGETS[law])
        target = ref.verify(law, 0)
        for slots in (512, 2048, 4096):
            errors = ref.errors(dev.observe(dev.initial(slots)), target)
            if not np.all(abs(errors) <= 1):
                raise ValueError("initialization outside budget")


class _Tickets(np.random.Generator):
    """Use a fixed permutation and a successful ticket without sampling."""

    def permutation(self, values):
        return values.copy()

    def random(self, size):
        return np.zeros(size)


def controls():
    """Check the 7+3 cross-slot loss and a real pre-draw guard rejection."""
    box = dev.create_resolved_particle_data(
        masses=[1e-12, 2e-12],
        density=1000,
        population=[7, 3],
        volume=1,
        charge=0,
    )
    rng = _Tickets(np.random.PCG64(11))
    result = dev.propose(box, rng, "constant", 0.01 / ref.K, GUARD)
    d = result.diagnostics
    np.testing.assert_allclose(
        [d.max_probability, d.represented_loss, d.deficit],
        [0.07, 3, 0],
        rtol=1e-14,
        atol=0,
    )
    try:
        dev.propose(box, rng, "constant", 0.04 / ref.K, GUARD)
    except ValueError as exc:
        if not str(exc).startswith("probability exceeds ceiling"):
            raise
    else:
        raise ValueError("guard admitted a probability of 0.28")
    return {"positive_loss": d.represented_loss, "rejected": 0.28}


def _validate(row, design, seed):
    """Require the canonical design and seed sequence even after a failure."""
    for name, value in (design | {"seed": seed}).items():
        if type(row[name]) is not type(value) or row[name] != value:
            raise ValueError(f"unexpected {name} in seed block")
    if not 0 <= row["max_bound"] <= GUARD:
        raise ValueError("invalid bound")
    if audit._failure(row, design["steps"]) is None:
        audit._bins(row["bins"])
        if not (
            0 <= row["omitted"] <= 1
            and 1 <= row["effective"] <= row["active"] <= design["slots"]
            and 1 <= row["maximum"] <= ref.N0 // design["slots"]
        ):
            raise ValueError("invalid trajectory diagnostics")


def _cohort(design, rows, target):
    """A rejected seed invalidates the entire cohort, including its means."""
    for row, seed in zip(rows, SEEDS, strict=True):
        _validate(row, design, seed)
    summary, values = dev.summarize(rows, target)
    if values is not None:
        water = np.array([row["bins"][2] for row in rows])
        summary.update(
            empty_overflow=int(np.count_nonzero(water[:, -1] == 0)),
            empty_tail=int(np.count_nonzero(water[:, -3:].sum(axis=1) == 0)),
        )
    return design | summary, values


def collect(rows):
    """Rebuild all 12 absolute blocks and six paired time differences."""
    cells, samples = [], {}
    references = {law: ref.verify(law, t) for law, t in ref.TARGETS.items()}
    iterator = iter(rows)
    for design in designs():
        block = [next(iterator, None) for _ in SEEDS]
        if None in block:
            raise ValueError("incomplete seed block")
        law = design["law"]
        cell, values = _cohort(design, block, references[law])
        cells.append(cell)
        samples[law, design["slots"], design["steps"]] = values
    if any(True for _ in iterator):
        raise ValueError("extra trajectories")
    if any(values is None for values in samples.values()):
        return cells, None
    contrasts = [
        samples[law, 2048, steps] - samples[law, 2048, 256]
        for law in ref.TARGETS
        for steps in LEVELS[:-1]
    ]
    family = np.hstack([*samples.values(), *contrasts])
    if family.shape != (len(SEEDS), 360) or not np.isfinite(family).all():
        raise ValueError("invalid simultaneous family")
    return cells, family


def bootstrap(residual):
    """Draw whole matched seed blocks once, with original-sample SEs."""
    n = len(residual)
    rng = np.random.Generator(np.random.PCG64(122700))
    weights = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
    return np.abs(weights @ residual / n).max(axis=1)


def _bands(cells, mean, se, critical):
    targets = [(cell, "absolute") for cell in cells]
    targets.extend(
        (cell, "time")
        for cell in cells
        if cell["slots"] == 2048 and cell["steps"] != 256
    )
    passed = True
    for (cell, name), center, error in zip(
        targets, mean.reshape(-1, 20), se.reshape(-1, 20), strict=True
    ):
        worst = float(np.max(abs(center) + critical * error))
        cell[name] = dict(mean=center.tolist(), se=error.tolist(), worst=worst)
        if cell["slots"] == 2048 and worst > 1:
            passed = False
    return passed


def decision(rows, maxima_for):
    """Use a stored or newly computed maximum per draw, never refit on audit."""
    checks = controls()
    cells, samples = collect(rows)
    report = dict(controls=checks, cells=cells, passed=False, critical=None)
    if samples is None:
        return report | {"stop": "rejected cohort"}
    # None of the 360 endpoints is a known invariant. Conserved material
    # is checked separately, without estimating a sampling interval.
    constant = (samples == samples[0]).all(axis=0)
    mean = samples.mean(axis=0)
    se = samples.std(axis=0, ddof=1) / np.sqrt(len(samples))
    unresolved = np.flatnonzero(constant | (se <= 0) | ~np.isfinite(se))
    if unresolved.size:
        return report | {"stop": "zero spread", "columns": unresolved.tolist()}
    maxima = np.asarray(maxima_for((samples - mean) / se))
    if (
        maxima.shape != (DRAWS,)
        or not np.isfinite(maxima).all()
        or (maxima < 0).any()
    ):
        raise ValueError("invalid bootstrap maxima")
    critical = float(np.quantile(maxima, 0.95, method="higher"))
    if critical <= 0:
        raise ValueError("invalid simultaneous multiplier")
    passed = _bands(cells, mean, se, critical)
    return report | dict(
        maxima=maxima.tolist(), critical=critical, passed=passed
    )


def _archive(path, maxima_for):
    with path.open() as rows:
        report = decision(map(json.loads, rows), maxima_for)
    with path.open("rb") as raw:
        report["sha256"] = hashlib.file_digest(raw, "sha256").hexdigest()
    return report


def verify(output):
    """Reject stale or mispaired evidence before publication, without RNG."""
    report = json.loads((output / "results.json").read_text())
    rebuilt = _archive(output / RAW, lambda _: report["maxima"])
    expected = json.dumps(rebuilt, sort_keys=True)
    if json.dumps(report, sort_keys=True) != expected:
        raise ValueError("archive disagrees with trajectory evidence")
    return rebuilt


def run(output):
    """Run the preregistered experiment once in a new directory on Linux."""
    output.mkdir()
    preflight()
    controls()
    with (output / RAW).open("x", buffering=1) as raw:
        for design in designs():
            print(design, flush=True)
            start = dev.initial(design["slots"])
            for seed in SEEDS:
                result = dev.trajectory(
                    start, seed, design["law"], design["steps"], GUARD
                )
                print(json.dumps(design | result, allow_nan=False), file=raw)
    report = _archive(output / RAW, bootstrap)
    with (output / "results.json").open("x") as result_file:
        print(json.dumps(report, allow_nan=False), file=result_file)
    verify(output)
    print("Analytical grids passed", report["passed"])
    print(Path("/proc/self/status").read_text().split("VmPeak:")[1][:160])


if __name__ == "__main__":
    if len(sys.argv) != 2 or os.environ.get("PYTHONPATH") != str(ROOT):
        raise SystemExit("use the refinement launcher from the checkout root")
    run(Path(sys.argv[1]))
