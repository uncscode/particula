"""Fast controls for the analytical study, without running the ensembles."""

from itertools import combinations, permutations

import numpy as np
import pytest
from particula.particles.particle_data_initialization import (
    create_resolved_particle_data,
)
from scripts.super_droplet_study import development as dev
from scripts.super_droplet_study import protocol
from scripts.super_droplet_study import reference as ref


@pytest.mark.parametrize("law", ref.TARGETS)
def test_continuum_and_overflow(law):
    """Check the zero-time limit and detect loss of the open upper bin."""
    np.testing.assert_allclose(
        ref.verify(law, 0)[0], -np.diff(np.exp(-ref.EDGES)), atol=1e-14
    )
    assert ref.density(law, 0, 0) == 1
    actual = ref.verify(law, ref.TARGETS[law])
    truncated = actual.copy()
    truncated[:, -1] = 0
    assert actual[2, -1] > 0.02
    assert abs(ref.errors(truncated, actual)[2]) > 1
    assert (
        abs(ref.errors(ref.spectrum(law, 2 * ref.TARGETS[law]), actual)[0]) > 1
    )


def test_split_same_inventory():
    """Compare integer group totals, not just the number of occupied slots."""
    reference = dev.initial(512)
    for n in (2048, 4096):
        box = dev.initial(n)
        np.testing.assert_array_equal(
            box.population.reshape(512, -1).sum(axis=1), reference.population[0]
        )
        np.testing.assert_array_equal(
            box.masses.ravel(), np.repeat(reference.masses.ravel(), n // 512)
        )
        np.testing.assert_allclose(
            dev.observe(box), dev.observe(reference), rtol=2e-14, atol=0
        )
    with pytest.raises(ValueError):
        dev.initial(513)


class _Match(np.random.Generator):
    """Select one exact matching and force positive tickets to succeed."""

    order = (0, 1, 2)

    def permutation(self, values):
        return values[list(self.order)]

    def random(self, size):
        return np.zeros(size)


def _expanded(box, law):
    """Count every physical unordered pair directly, including siblings."""
    w = box.population[0].astype(int)
    y = box.masses[0, :, 0] / (1000 * ref.X0)
    within = cross = 0
    for i, j in combinations(np.repeat(np.arange(len(w)), w), 2):
        kernel = 1 if law == "constant" else y[i] + y[j]
        if i == j:
            within += kernel
        else:
            cross += kernel
    assert dev.omitted(law, w, y) == pytest.approx(within / (within + cross))
    return cross


@pytest.mark.parametrize("law", ref.TARGETS)
def test_frozen_loss_and_hidden_pairs(law):
    """Integrate the native pass over every ordering, then audit a split."""
    rng = _Match(np.random.PCG64(11))
    box = create_resolved_particle_data(
        masses=np.array([1, 2, 4]) * 1000 * ref.X0,
        density=1000,
        population=[6, 6, 3],
        volume=1,
        charge=0,
    )
    expected = _expanded(box, law) * 0.001
    losses = []
    for order in permutations(range(3)):
        rng.order = order
        result = dev.propose(box, rng, law, 0.001 / ref.K, 1)
        d = result.diagnostics
        losses.append(d.max_probability * d.represented_loss)
        if order[:2] == (0, 1):
            np.testing.assert_array_equal(
                result.particle.population, [[3, 3, 3]]
            )
            _expanded(result.particle, law)
    assert np.mean(losses) == pytest.approx(expected, rel=1e-14, abs=0)
    assert np.mean(losses) * 2 / 3 != pytest.approx(
        expected
    )  # even-n correction
    assert dev.omitted(law, np.array([7]), np.array([1])) == 1
    assert dev.omitted(law, np.array([1]), np.array([1])) is None


def test_seven_three():
    """The frozen finite rate includes 24 partners hidden inside slots."""
    box = create_resolved_particle_data(
        masses=[1e-12, 2e-12],
        density=1000,
        population=[7, 3],
        volume=1,
        charge=0,
    )
    rng = _Match(np.random.PCG64(11))
    rng.order = (0, 1)
    d = dev.propose(box, rng, "constant", 0.01 / ref.K, 1).diagnostics
    assert d.max_probability == pytest.approx(0.07)
    assert d.max_probability * d.represented_loss == pytest.approx(0.21)
    assert _expanded(box, "constant") == 21
    assert dev.omitted("constant", box.population[0], None) == pytest.approx(
        24 / 45
    )
    with pytest.raises(ValueError, match="ticket spacing"):
        dev.propose(box, rng, "constant", 1e-20 / ref.K, 1)


def test_fail_closed(monkeypatch):
    """Cap exhaustion or one failed member invalidates the whole cohort."""
    monkeypatch.setattr(dev, "MAX_PASSES", 1)
    start = dev.initial(512)
    row = dev.trajectory(start, 121600, "constant", 2, 1)
    assert row["failure"] == "work cap" and row["done"] == 1
    good = dev.trajectory(start, 121601, "constant", 1, 1)
    summary, errors = dev.summarize([row, good], None)
    assert errors is None and "mean_bins" not in summary
    cells = [
        dict(slots=n, ceiling=c, failures={}, absolute={"worst": 0.5})
        for _, n, c, _ in dev.designs()
    ]
    assert dev.choose(cells) == 1
    cells[12].update(summary)
    assert dev.choose(cells) == 0.5
    cells[8]["time"] = {"worst": 1.01}
    assert dev.choose(cells) == 0.25


def test_composition_swap():
    """Bulk checks miss a full species CDF error at the small radius."""
    mass = np.array([[1, 0], [1, 0], [0, 2]]) * 1e-18

    def box(values):
        return create_resolved_particle_data(
            masses=values,
            density=[1000, 1000],
            population=[1, 1, 1],
            charge=[0, 0, 0],
            volume=1,
        )

    first, second = box(mass), box(mass[:, ::-1])
    for field in ("radii", "population", "charge", "species_mass_inventory"):
        np.testing.assert_array_equal(
            getattr(first, field), getattr(second, field)
        )

    def profile(particle):
        masses = particle.masses[0] * particle.population[0, :, None]
        return masses[particle.radii[0] <= 64e-9].sum(axis=0) / masses.sum(
            axis=0
        )

    np.testing.assert_array_equal(abs(profile(first) - profile(second)), [1, 1])


def test_reserved_design_limits():
    """Exercise planning only, without producing a qualification stream."""
    cells = list(protocol.cells())
    assert len(set(cells)) == len(cells) == 60
    assert protocol.sample_size(0) == 128
    assert protocol.sample_size(4) == 1024
    with pytest.raises(ValueError, match="inconclusive"):
        protocol.sample_size(4.01)
