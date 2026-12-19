"""Independent checks at the two committed dry observation boundaries."""

import hashlib
import math
from dataclasses import asdict

import numpy as np
import observables

MEMBERS = 8192
DENSITY = 1400
TOL = 2e-12
CLOCKS = (20, 40)


def require(condition, reason):
    """Fail closed even under optimized Python."""
    if not condition:
        raise ValueError(reason)


def fingerprint(box):
    """Include order, inactive slots and the represented air volume."""
    digest = hashlib.sha256()
    for field in ("population", "masses", "density", "volume", "charge"):
        array = getattr(box, field)
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _inventory(n, masses, mass, status):
    """Reconstruct integer tags and separately reconcile both fp64 budgets."""
    units = mass * np.array([1, 8])
    tags = np.rint(masses / units)
    require(
        np.allclose(masses, tags * units, rtol=TOL, atol=0)
        and np.max(tags @ [1, 8]) <= 4096
        and np.array_equal(n @ tags, [4096, 4096]),
        "invalid monomer composition or inventory",
    )
    species = [math.fsum(n * col) for col in masses.T]
    volume = math.fsum(n * (masses.sum(axis=1) / DENSITY))
    expected = np.r_[4096 * units, 4096 * units.sum() / DENSITY]
    actual = np.array([[*species, volume], [*status.species, status.volume]])
    drift = float(np.max(np.abs(actual / expected - 1)))
    require(drift <= TOL, "species mass or material volume drift")
    return drift


def _snapshot(box, status, arm, path, clock, mass):
    weight, passes = arm
    size = MEMBERS // weight
    require(
        (status.weight, status.passes, status.box_id) == (*arm, path)
        and status.time == clock
        and status.completed * 40 == passes * clock
        and status.algorithm_mode == "optimized"
        and status.max_volume_index == 4096
        and status.rng_pool_size == passes * (2 * size + 256)
        and 0 < status.rng_words_consumed <= status.rng_pool_size,
        "wrong box, clock, mode, lattice or random pool",
    )
    require(
        box.population.shape == box.charge.shape == (1, size)
        and box.masses.shape == (1, size, 2)
        and np.array_equal(box.volume, [MEMBERS / 1e13])
        and np.array_equal(box.density, [DENSITY, DENSITY])
        and not box.charge.any(),
        "wrong layout, volume, density or charge",
    )
    n, masses = box.population[0], box.masses[0]
    require(
        np.all((n >= 0) & (n <= weight) & (n == np.rint(n)))
        and np.isfinite(masses).all()
        and (masses >= 0).all()
        and np.array_equal(n > 0, masses.sum(axis=1) > 0),
        "invalid active or free slot",
    )
    require(
        n.sum() == status.members == MEMBERS - status.total_loss
        and status.total_events
        <= status.total_loss
        <= weight * status.total_events,
        "incorrect number debit",
    )
    return dict(
        status=asdict(status),
        sha256=fingerprint(box),
        drift=_inventory(n, masses, mass, status),
        active=int(np.count_nonzero(n)),
        ess=float(n.sum() ** 2 / (n @ n)),
        largest=int(n.max()),
    )


def resident_path(run, arm, path, mass, identity):
    """Check progression, PCG64 core and each detached snapshot before use."""
    first, last = run.status_20s, run.status_40s
    require(
        run.identity == first.identity == last.identity == identity
        and run.algorithm_mode == "optimized",
        "wrong resident identity",
    )
    events = last.total_events - first.total_events
    loss = last.total_loss - first.total_loss
    require(
        0 < first.total_events < last.total_events
        and last.total_events >= 10
        and events <= loss <= arm[0] * events
        and last.total_loss >= 0.01 * MEMBERS
        and first.rng_words_consumed < last.rng_words_consumed,
        "insufficient activity or inconsistent progression",
    )
    states = run.snapshot_20s, run.snapshot_40s
    checks = [
        _snapshot(box, status, arm, path, clock, mass)
        for box, status, clock in zip(
            states, (first, last), CLOCKS, strict=True
        )
    ]
    rng = np.random.PCG64([0x47324201, 2, *arm, path])
    rng.advance(last.rng_words_consumed)
    require(
        rng.state["state"] == run.pcg64_state_40s["state"],
        "wrong final PCG64 core",
    )
    values = [observables.grouped(box, mass, 8) for box in states]
    return values, checks
