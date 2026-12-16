"""Physical and transactional checks of private Brownian proposals."""

from itertools import combinations
from math import exp, hypot, pi, sqrt

import numpy as np
import pytest
from particula.dynamics import BrownianCoagulationStrategy
from particula.dynamics.coagulation import (
    _statistical_size_first as statistical,
)
from particula.dynamics.coagulation.particle_resolved_step import (
    _super_droplet as sd,
)
from particula.dynamics.coagulation.particle_resolved_step import (
    _super_droplet_brownian as brownian,
)
from particula.dynamics.coagulation.particle_resolved_step.tests.super_droplet_native_test import (
    _box,
    _check_transfer,
    _NoDraw,
)
from particula.util import constants as const


def _step(box, rng, certificate="grouped", **options):
    """Use the same physical controls unless the test varies them."""
    controls = dict(temperature=293.15, pressure=101325.0, h=1e11, ceiling=1.0)
    controls.update(options)
    return brownian._propose_brownian(
        box, rng=rng, certificate=certificate, **controls
    )


def _scalar(radius, mass, temperature, pressure):
    """Derive scalar SI transport without the production property functions."""
    ref = const.REF_TEMPERATURE_STP
    s = const.SUTHERLAND_CONSTANT
    viscosity = (
        const.REF_VISCOSITY_AIR_STP
        * (temperature / ref) ** 1.5
        * (ref + s)
        / (temperature + s)
    )
    path = (
        viscosity
        / pressure
        * sqrt(
            pi
            * const.GAS_CONSTANT
            * temperature
            / (2 * const.MOLECULAR_WEIGHT_AIR)
        )
    )
    kn = path / radius
    slip = 1 + kn * (1.257 + 0.4 * exp(-1.1 / kn))
    energy = const.BOLTZMANN_CONSTANT * temperature
    diffusion = energy * slip / (6 * pi * viscosity * radius)
    speed = sqrt(8 * energy / (pi * mass))
    length = 8 * diffusion / (pi * speed)
    diameter = 2 * radius
    distance = ((diameter + length) ** 3 - (diameter**2 + length**2) ** 1.5) / (
        3 * diameter * length
    ) - diameter
    return diffusion, speed, distance


def _fuchs(radii, masses, i, j, temperature, pressure):
    """Use the textbook quotient (Seinfeld and Pandis, 2016, Eq. 13.56)."""
    d1, c1, g1 = _scalar(radii[i], masses[i], temperature, pressure)
    d2, c2, g2 = _scalar(radii[j], masses[j], temperature, pressure)
    radius = radii[i] + radii[j]
    diffusion = d1 + d2
    return (4 * pi * diffusion * radius) / (
        radius / (radius + hypot(g1, g2))
        + 4 * diffusion / (radius * hypot(c1, c2))
    )


@pytest.mark.parametrize(
    "temperature,pressure", [(293.15, 101325), (265, 72000)]
)
def test_active_pairs_against_scalar_and_native(temperature, pressure):
    """Resolve equal radii of different mass, and leave holes out of transport."""
    box = _box([3, 0, 1, 9, 2, 0, 7])
    box.density[:] = [2000, 1000, 1500]
    box.masses[0, [0, 2]] = [[2e-19, 0, 0], [0, 1e-19, 0]]
    active = np.flatnonzero(box.population)
    radii, masses = box.radii[0], box.total_mass[0]
    assert radii[0] == radii[2] and masses[0] != masses[2]
    dense = BrownianCoagulationStrategy("particle_resolved").kernel(
        box, temperature, pressure, algorithm_mode="reference"
    )
    assert np.all(dense[[1, 5]] == 0) and np.all(dense[:, [1, 5]] == 0)
    i, j = np.array(list(combinations(active, 2))).T
    actual = brownian._prepare(box, active, temperature, pressure, "grouped")
    expected = [
        _fuchs(radii, masses, a, b, temperature, pressure)
        for a, b in zip(i, j, strict=True)
    ]
    properties = statistical._get_properties(
        box.masses[0, active], box.density, temperature, pressure
    )
    values = actual.kernel(i, j)
    np.testing.assert_array_equal(values, actual.kernel(j, i))
    for reference in (
        expected,
        dense[i, j],
        statistical._get_pair_kernel(
            properties, *np.triu_indices(len(active), 1)
        ),
    ):
        np.testing.assert_allclose(values, reference, rtol=2e-14, atol=0)


def test_all_group_edges_and_feasible_envelopes():
    """Check every distinct pair across both sides of all log boundaries."""
    edges = np.linspace(np.log(1e-9), np.log(1e-6), brownian._GROUPS + 1)
    lower, upper = edges[1:-1] - 1e-12, edges[1:-1] + 1e-12
    radius = np.exp(np.sort(np.r_[edges, lower, upper]))
    groups = brownian._radius_groups(radius)
    assert groups[0] == 0 and groups[-1] == brownian._GROUPS - 1
    for k in range(1, brownian._GROUPS):
        assert groups[3 * k - 2] == k - 1 and groups[3 * k] == k
    weights = np.arange(1, len(radius) + 1, dtype=float)[::-1]
    properties = (
        radius,
        1e-17 / radius,
        radius[::-1],
        np.sqrt(1 / radius),
    )
    kernels, counts = brownian._bounds(properties, weights, "grouped")
    pairs = list(combinations(range(len(radius)), 2))
    feasible = sorted({(groups[i], groups[j]) for i, j in pairs})
    limits = dict(zip(feasible, kernels * counts, strict=True))
    for i, j in pairs:
        exact = statistical._get_pair_kernel(properties, i, j)
        assert (
            exact * max(weights[i], weights[j]) <= limits[groups[i], groups[j]]
        )
    assert not brownian._radius_groups(np.full(3, 1e-8)).any()


def test_weighted_group_admission():
    """A singleton with high count cannot take the extreme pair's kernel."""
    box = _box([1, 10000, 1])
    box.masses[:] = 0
    box.masses[0, :, 0] = 4 * pi / 3 * 1800 * np.array([1e-8, 1e-7, 1e-6]) ** 3
    law = brownian._prepare(box, np.arange(3), 293.15, 101325, "grouped")
    assert law.kernels.size == 3  # No self-pairs within singleton groups.
    h = 0.5 / (3 * max(law.kernels * law.counts))
    assert h * 3 * max(law.kernels) * max(law.counts) > 1
    d = _step(box, np.random.default_rng(7), h=h).diagnostics
    assert d.probability_bound == pytest.approx(0.5, rel=1e-15)
    assert 0 < d.max_probability <= d.probability_bound
    with pytest.raises(ValueError, match="maximum h"):
        _step(box, _NoDraw(np.random.PCG64(7)), "global", h=h)


class _FirstTicket(np.random.Generator):
    """Force each strictly positive candidate without changing admission."""

    def random(self, size):
        return np.zeros(size)


@pytest.mark.parametrize("volume", [0.25, 4.0])
def test_forced_brownian_product(volume):
    """Use pre-transfer counts once and conserve charge and trace lanes."""
    box = _box([7, 0, 3], volume)
    box.charge[0] = [2**52, 0, -(2**52) + 1]
    old = box.copy()
    rng = _FirstTicket(np.random.PCG64(1))
    result = _step(box, rng, allow_passive_charge=True)
    expected = _fuchs(box.radii[0], box.total_mass[0], 0, 2, 293.15, 101325)
    assert result.diagnostics.max_probability == pytest.approx(
        expected * 7 * 1e11 / volume, rel=2e-14, abs=0
    )
    _check_transfer(old, result, 3)
    np.testing.assert_array_equal(result.particle.population, [[4, 0, 3]])
    np.testing.assert_array_equal(result.particle.charge, [[2**52, 0, 1]])
    np.testing.assert_array_equal(
        result.particle.masses[0, :2], old.masses[0, :2]
    )
    np.testing.assert_array_equal(
        result.particle.masses[0, 2], old.masses.sum(axis=1)[0]
    )
    for name in ("masses", "population", "charge"):
        np.testing.assert_array_equal(getattr(box, name), getattr(old, name))


def test_same_seed_same_trajectory(monkeypatch):
    """Recompute transport each pass, using a fresh whole-box matching."""
    boxes = [_box([7, 0, 3, 9, 1, 0, 4], 0.25) for _ in range(2)]
    streams = [np.random.default_rng(15) for _ in boxes]
    replay = np.random.default_rng(15)
    original = brownian._get_brownian_transport
    seen = []

    def observe(radius, mass, temperature, pressure):
        seen.append((radius.copy(), mass.copy(), temperature, pressure))
        return original(radius, mass, temperature, pressure)

    monkeypatch.setattr(brownian, "_get_brownian_transport", observe)
    for step in range(24):
        box = boxes[0]
        active = np.flatnonzero(box.population)
        pairs = replay.permutation(active)[: 2 * (len(active) // 2)].reshape(
            -1, 2
        )
        i, j = pairs.T
        temperature = 270.0 + step
        dense = BrownianCoagulationStrategy("particle_resolved").kernel(
            box, temperature, 101325, algorithm_mode="reference"
        )
        factor = len(active) if len(active) % 2 else len(active) - 1
        counts = np.maximum(box.population[0, i], box.population[0, j])
        probabilities = factor * dense[i, j] * counts * 1e12 / 0.25
        hits = replay.random(len(i)) < probabilities
        loss = np.minimum(box.population[0, i], box.population[0, j])[
            hits
        ].sum()
        for k, certificate in enumerate(("global", "grouped")):
            result = _step(
                boxes[k],
                streams[k],
                certificate,
                h=1e12,
                temperature=temperature,
            )
            assert len(seen) == step * 2 + k + 1
            radii, mass, t, p = seen[-1]
            np.testing.assert_array_equal(radii, box.radii[0, active])
            np.testing.assert_array_equal(mass, box.total_mass[0, active])
            assert (t, p) == (temperature, 101325)
            d = result.diagnostics
            assert d.candidates == len(i)
            assert d.max_probability == pytest.approx(
                probabilities.max(), rel=2e-14, abs=0
            )
            assert d.max_probability <= d.probability_bound
            assert streams[k].bit_generator.state == replay.bit_generator.state
            _check_transfer(boxes[k], result, loss)
            boxes[k] = result.particle
        for name in ("masses", "population", "charge"):
            np.testing.assert_array_equal(
                getattr(boxes[0], name), getattr(boxes[1], name)
            )
    assert boxes[0].population.sum() < 24


def test_inactive_and_zero_work(monkeypatch):
    """Do not evaluate transport or consume a draw when nothing can collide."""
    rng = _NoDraw(np.random.PCG64(1))
    box = _box([1, 0, 2])
    law = brownian._prepare(box, np.array([0, 2]), 293, 101325, "grouped")
    with pytest.raises(ValueError, match="inactive"):
        law.kernel(np.array([0]), np.array([1]))
    monkeypatch.setattr(brownian, "_get_brownian_transport", pytest.fail)
    for counts, h in (([1, 0, 2], 0), ([0, 5], 1), ([0, 0], 1)):
        result = _step(_box(counts), rng, h=h)
        assert (
            result.diagnostics.candidates
            == result.diagnostics.probability_bound
            == 0
        )
        np.testing.assert_array_equal(result.particle.population, [counts])
    with pytest.raises(TypeError, match="generator"):
        _step(box, None, h=0)
    with pytest.raises(ValueError, match="certificate"):
        _step(box, rng, "unknown", h=0)
    box.charge[0, 0] = 1
    with pytest.raises(ValueError, match="allow_passive_charge"):
        _step(box, rng, h=0)


class _TracedGenerator(_FirstTicket):
    """Record the order of random draws, including any premature tickets."""

    def __init__(self, bit_generator):
        super().__init__(bit_generator)
        self.calls = []

    def permutation(self, values):
        result = super().permutation(values)
        self.calls.append("permutation")
        return result

    def random(self, size):
        self.calls.append("tickets")
        return super().random(size)


@pytest.mark.parametrize("fault", ["count", "probability", "kernel", "charge"])
def test_late_fault_rolls_back(monkeypatch, fault):
    """Roll back faults after permutation and replay the unmodified stream."""
    box = _box([7, 0, 3])
    rng = _TracedGenerator(np.random.PCG64(42))
    clean = _FirstTicket(np.random.PCG64(42))
    if fault == "charge":
        box.charge[0] = [2**53, 0, 1]
    old = box.copy()
    with monkeypatch.context() as patch:
        if fault == "count":
            bounds = brownian._bounds

            def wrong_counts(*args):
                kernels, counts = bounds(*args)
                return kernels, np.ones_like(counts)

            patch.setattr(brownian, "_bounds", wrong_counts)
            reason = "outside certified bound"
        elif fault == "probability":
            patch.setattr(
                sd, "_selected_probabilities", lambda *_: np.array([np.nan])
            )
            reason = "outside certified bound"
        elif fault == "kernel":
            pair_kernel = brownian._get_pair_kernel

            def fail_selected(*args):
                if not rng.calls:
                    return pair_kernel(*args)
                rng.calls.append("selected")
                return np.array([0.0])

            patch.setattr(brownian, "_get_pair_kernel", fail_selected)
            reason = "Brownian kernel"
        else:
            reason = "product charge"
        with pytest.raises(ValueError, match=reason):
            _step(box, rng, allow_passive_charge=True)
    if fault == "kernel":
        assert rng.calls == ["permutation", "selected"]
    assert rng.bit_generator.state == clean.bit_generator.state
    for name in ("masses", "population", "charge"):
        np.testing.assert_array_equal(getattr(box, name), getattr(old, name))
    box.charge[:] = 0
    assert _step(box, rng).diagnostics == _step(box, clean).diagnostics
    assert rng.bit_generator.state == clean.bit_generator.state


def test_unrepresentable_transport(monkeypatch):
    """Reject invalid active transport before a favorable pair can be drawn."""
    rng = _NoDraw(np.random.PCG64(1))
    with pytest.raises(FloatingPointError):
        _step(_box([1, 2]), rng, pressure=1e-300)
    monkeypatch.setattr(
        brownian,
        "_get_brownian_transport",
        lambda r, *_: (r, np.full_like(r, np.nan), r),
    )
    with pytest.raises(ValueError, match="Brownian transport"):
        _step(_box([1, 2]), rng)


def test_negative_lengths_and_selected_work(monkeypatch):
    """Bound absolute lengths and evaluate only one matched vector of slots."""
    box = _box([3] * 33 + [0, 4, 5])
    active = np.flatnonzero(box.population)
    rng = np.random.default_rng(17)
    expected = np.random.default_rng(17).permutation(active)[:-1].reshape(-1, 2)
    transport = brownian._get_brownian_transport
    evaluate = brownian._get_pair_kernel
    calls = []

    def negative(*args):
        diffusion, distance, speed = transport(*args)
        return diffusion, -np.abs(distance), speed

    def record(properties, i, j):
        assert np.all(properties[2] >= 0)
        calls.append(np.column_stack((i, j)))
        return evaluate(properties, i, j)

    monkeypatch.setattr(brownian, "_get_brownian_transport", negative)
    monkeypatch.setattr(brownian, "_get_pair_kernel", record)
    _step(box, rng, h=1e9)
    bounds, selected = calls
    assert len(bounds) <= brownian._GROUPS * (brownian._GROUPS + 1) // 2
    np.testing.assert_array_equal(active[selected], expected)
