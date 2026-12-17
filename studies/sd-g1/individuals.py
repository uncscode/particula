"""Two independent unit-record arms. Only one uses disjoint random pairs."""
# ruff: noqa: S101  -- opt-in pytest assertions

from copy import deepcopy
from math import ceil
from unittest.mock import patch

import numpy as np
from controls import fuchs, scalar
from matched import P, T, sd, validate
from particula.dynamics import BrownianCoagulationStrategy
from particula.dynamics.coagulation.coagulation_strategy import _native_step
from particula.dynamics.coagulation.particle_resolved_step import (
    particle_resolved_method as method,
)
from particula.extension_fields import ExtensionFields, FieldSpec


def classes(x):
    """Bound before allocating a table on the few occupied mass classes."""
    r = x.radii[0]
    active = np.flatnonzero(x.population)
    nodes, first, counts = np.unique(
        r[active], return_index=True, return_counts=True
    )
    if len(nodes) > 32:
        raise ValueError("too many radius classes")
    total = x.total_mass[0]
    masses = total[active[first]]
    index = np.searchsorted(nodes, r)
    np.testing.assert_allclose(
        total[active], masses[index[active]], rtol=2e-15, atol=0
    )
    props = [scalar(a, b) for a, b in zip(nodes, masses, strict=True)]
    table = np.array([[fuchs(a, b) for b in props] for a in props])
    return active, nodes, index, counts, table


def sampled(x, h, rng):
    """Random partition into two equally sized teams and one possible bye."""
    active, _, idx, _, table = classes(x)
    n = len(active)
    half = n // 2
    order = rng.permutation(active)
    a, b = order[:half], order[half : 2 * half]
    k = table[idx[a], idx[b]]
    p = k * h * n * (n - 1) / (2 * half * x.volume[0])
    assert np.all((p > 2**-53) & (p < 0.25))
    chosen = rng.uniform(size=half) < p
    donor, recipient = a[chosen], b[chosen]
    x.masses[0, recipient] += x.masses[0, donor]
    x.masses[0, donor] = 0
    x.population[0, donor] = 0
    return dict(trials=half, accepted=len(donor), pmax=p.max())


def native_grid(x, strategy, h):
    """Audit the same grid, endpoint envelope and cap before native draws."""
    active, r, _, counts, truth = classes(x)
    edges = np.r_[r[0] / 2, (r[1:] + r[:-1]) / 2, r[-1] * 2]
    strategy.particle_resolved_radius = edges
    binned = _native_step.binned_kernel_data(x, edges)
    grid = binned.radii[0]
    np.testing.assert_array_equal(grid, r)
    kernel = strategy.kernel(binned, T, P)
    if len(r) > 1:
        _, lookup = method._make_bilinear_interpolator(kernel, r)
        a, b = np.meshgrid(r, r)
        values = lookup(a.ravel(), b.ravel()).reshape(kernel.shape)
    else:
        values = kernel
    np.testing.assert_allclose(values, truth, rtol=2e-14, atol=0)
    _, bins = method._bin_particles(r, r)
    trials = 0
    for i, j in method._get_bin_pairs(bins):
        left = np.flatnonzero(bins == i)
        right = np.flatnonzero(bins == j)
        a, b = int(counts[left].sum()), int(counts[right].sum())
        events = a * (b - 1) // 2 if i == j else a * b
        if not events:
            continue
        # Only the first bin can contain two radii. Its minimum remains
        # available provided even all previous tests cannot consume it.
        if len(left) > 1 and counts[left[0]] <= trials:
            raise ValueError("unstable donor endpoint")
        majorant = values[left[0], right[-1]]
        tests = ceil(majorant * h * events / x.volume[0])
        if (
            tests > 10 * max(a, b)
            or majorant < values[np.ix_(left, right)].max()
        ):
            raise ValueError("unsafe native trial bound")
        trials += tests
    assert trials < len(active)
    return dict(
        nodes=len(grid),
        trial_bound=trials,
        K_error=np.max(abs(values / truth - 1)),
    )


class Observed(np.random.Generator):
    """Observe actual acceptance draws without replacing the native law."""

    def reset(self):
        """Start a fresh count for this pass."""
        self.trials = self.accepted = self.pmax = 0
        self.pending = None

    def probabilities(self, *args):
        """Observe clipping hazards before the native random draw."""
        p = self.calculate(*args)
        assert self.pending is None and np.all((p >= 0) & (p <= 1))
        self.pending = p
        self.pmax = max(self.pmax, p.max())
        return p

    def uniform(self, *args, **kwargs):
        """Count successful tickets before native chain resolution."""
        draw = super().uniform(*args, **kwargs)
        assert self.pending is not None and self.pending.shape == draw.shape
        self.accepted += int(np.sum(draw < self.pending))
        self.trials += len(draw)
        self.pending = None
        return draw


def native(x, h, rng):
    """Publish the unit-record step only after checking both material tags."""
    before = validate(x)
    if x.density[0] != x.density[1] or np.any(x.population > 1):
        raise ValueError("native arm needs equal density and unit counts")
    candidate = x.copy()
    staged = Observed(deepcopy(rng.bit_generator))
    info = _native_candidate(candidate, h, staged)
    after = validate(candidate)
    # Recipient reuse and chain resolution can reduce the donor count.
    # The debit here is measured from state, not an independent donor tally.
    loss = before.members - after.members
    if not 0 <= loss <= info["accepted"] or np.any(candidate.population > 1):
        raise ArithmeticError("invalid native unit-record loss")
    sd._check_conservation(before, after, loss)

    # Preflight checked the owned, writable destinations before any draws.
    np.copyto(x.masses, candidate.masses)
    np.copyto(x.population, candidate.population)
    np.copyto(x.charge, candidate.charge)
    rng.bit_generator.state = staged.bit_generator.state
    return info


def _native_candidate(x, h, rng):
    """Collapse equal-density material on scratch storage and restore tags."""
    strategy = BrownianCoagulationStrategy("particle_resolved")
    strategy.random_generator = rng
    tags = ExtensionFields(dict(box=1, particle=x.population.size))
    for lane in range(2):
        tags.add(
            FieldSpec(
                f"g.one{lane}",
                ("box", "particle"),
                "kg",
                particle_policy="additive",
            ),
            x.masses[:, :, lane],
        )
    # Exact within-size total avoids shifting the one-point interpolation
    # node through a floating weighted mean of different compositions.
    x.masses[0, :, 0] = x.total_mass[0]
    x.masses[0, :, 1] = 0
    info = native_grid(x, strategy, h)
    rng.reset()
    rng.calculate = method._calculate_probabilities
    with patch.object(method, "_calculate_probabilities", rng.probabilities):
        _native_step.step_native(strategy, x, T, P, h, extension_fields=tags)
    assert rng.pending is None and rng.trials <= info["trial_bound"]
    np.testing.assert_allclose(
        tags["g.one0"] + tags["g.one1"], x.total_mass, rtol=2e-15, atol=0
    )
    for lane in range(2):
        x.masses[:, :, lane] = tags[f"g.one{lane}"]
    return dict(**info, trials=rng.trials, accepted=rng.accepted, pmax=rng.pmax)
