"""Check the initial cloud and rain drift of a frozen collection pass.

In a well-mixed box each physical pair contributes its merger change times
K/V (Gillespie 1972, Eqs. 3–4,
https://doi.org/10.1175/1520-0469(1972)029%3C1496:TSCMFC%3E2.0.CO;2).
For distinct slots of counts a >= b, the single-collection rule selects
the pair with probability 1/F and merges b pairs with probability F a K h/V
given selection (Shima et al. 2009, Eq. 20 and §5.1.3,
https://doi.org/10.1002/qj.441). Thus each additive moment sees a b K/V
times its one-merger change, independent of admitted step h here.

The manufactured products and probabilities are exactly representable.
This excludes sums that round across the cutoff in storage. These
finite-box means establish neither general trajectory accuracy nor a
large-population limit.
"""

from math import comb, exp

import numpy as np
import numpy.testing as npt
import pytest
from particula.dynamics.coagulation.particle_resolved_step._cloud_pair_reference import (
    cloud_pair_tendencies,
)
from particula.dynamics.coagulation.particle_resolved_step._super_droplet import (
    _propose,
)
from particula.particles.cloud_moments import project_cloud_moments
from particula.particles.particle_data import ParticleData

_CUTOFF = 2.0**-40  # kg per drop
_VOLUME = 0.25  # m³
_MD = 2.0  # kg dry air
_K0 = 2.0**-4  # m³/s
_WATER = (("water", 1000.0),)
_SCALE = _MD / np.array([_CUTOFF, 1, _CUTOFF, 1])


def _box(masses, counts):
    """Use masses in cutoff units and physical counts, never counts per m³."""
    return ParticleData(
        masses=np.array(masses)[None, :, None] * _CUTOFF,
        population=np.array([counts], dtype=np.float64),
        charge=np.zeros((1, len(counts))),
        density=np.array([1000.0]),
        volume=np.array([_VOLUME]),
        distribution_type="particle_resolved",
    )


def _inventory(box):
    """Return S = (Md qc/xt, Md Nc, Md qr/xt, Md Nr)."""
    fields = project_cloud_moments(
        box,
        water_index=0,
        materials=_WATER,
        dry_air_mass=np.array([_MD]),
        liquid_mass_cutoff=_CUTOFF,
    ).values
    return _SCALE * [
        fields["mass", "cloud"][0],
        fields["number", "cloud"][0],
        fields["mass", "rain"][0],
        fields["number", "rain"][0],
    ]


def _physical_drift(masses, zero_diagonal=False):
    """Sum all distinct physical pairs in units of (V/K0) dE[S]/dt."""
    rates = cloud_pair_tendencies(
        _box(masses, [1] * len(masses)),
        materials=_WATER,
        dry_air_mass=np.array([_MD]),
        liquid_mass_cutoff=_CUTOFF,
        kernel=lambda x, y: 0.0 if zero_diagonal and x == y else _K0,
    )
    return _SCALE * rates * (_VOLUME / _K0)


def _pass(box, h, rng, zero_diagonal=False):
    """Evaluate the manufactured kernel on the original slot masses."""
    masses = box.masses[0, :, 0]

    def kernel(left, right):
        if zero_diagonal:
            return _K0 * (masses[left] != masses[right])
        return np.full(left.size, _K0)

    return _propose(
        box,
        temperature=293.15,
        pressure=101325.0,
        h=h,
        rng=rng,
        kernel=kernel,
        kernel_bound=_K0,
    )


class _Round(np.random.Generator):
    """Supply one round-robin matching and a common integration point."""

    def __init__(self, shift, ticket):
        super().__init__(np.random.PCG64(0))
        self.shift = shift
        self.ticket = ticket

    def permutation(self, slots):
        """Hold one slot fixed, rotate the rest and pair opposite ends."""
        order = np.append(np.roll(slots[:-1], self.shift), slots[-1])
        half = len(order) // 2
        return np.column_stack((order[:half], order[half:][::-1])).ravel()

    def random(self, size):
        return np.full(size, self.ticket)


def _mean_change(box, h, zero_diagonal=False):
    """Integrate projected changes exactly for these even, occupied boxes.

    Each pair occurs once in F = n - 1 rounds. Disjoint mergers add, so
    only marginal probabilities matter. A shared ticket integrates the
    mean, not the variance. With K in {0, K0}, all thresholds are integer
    multiples of width. Strict comparison makes each left endpoint valid.
    """
    n = box.population.size
    assert n % 2 == 0 and np.all(box.population > 0)
    rounds = n - 1
    width = rounds * _K0 * h / _VOLUME
    largest = int(box.population.max())
    bound = largest * width
    assert 0 < bound < 1
    initial = _inventory(box)
    total = np.zeros(4)
    for shift in range(rounds):
        for i in range(largest + 1):
            ticket = i * width
            proposal = _pass(box, h, _Round(shift, ticket), zero_diagonal)
            assert proposal.diagnostics.probability_bound == bound
            delta = _inventory(proposal.particle) - initial
            assert delta[0] + delta[2] == 0
            assert delta[1] + delta[3] == -proposal.diagnostics.represented_loss
            total += delta * (width if i < largest else 1 - bound)
    return total / rounds


@pytest.mark.parametrize(
    "masses, expected",
    [
        ([3 / 8] * 8, (0, -28, 0, 0)),
        ([5 / 16] * 7 + [13 / 16], (-63 / 8, -35, 63 / 8, 7)),
    ],
)
def test_same_initial_moments_different_sampled_drift(masses, expected):
    """Only B has seven crossings of 9/8 each and 21 subcutoff pairs."""
    box = _box(masses, [1] * 8)
    npt.assert_array_equal(_inventory(box), [3, 8, 0, 0])
    npt.assert_array_equal(_physical_drift(masses), expected)
    for h in (0.25, 0.125):
        drift = _mean_change(box, h) * (_VOLUME / (_K0 * h))
        npt.assert_array_equal(drift, expected)


@pytest.mark.parametrize("zero_diagonal", [False, True])
@pytest.mark.parametrize(
    "groups, missing_pairs",
    [
        (((2,), (3, 1), (2,)), 5),
        (((1, 1), (2, 1, 1), (2,)), 2),
        (((1, 1), (1, 1, 1, 1), (1, 1)), 0),
    ],
)
def test_split_weights_at_fixed_inventory(groups, missing_pairs, zero_diagonal):
    """Halving h cannot replace omitted collisions inside a slot."""
    sizes = [1 / 4, 1 / 2, 5 / 4]
    masses = np.repeat(sizes, list(map(len, groups)))
    counts = np.concatenate(groups)
    box = _box(masses, counts)
    expanded = np.repeat(masses, counts)
    npt.assert_array_equal(expanded, [1 / 4] * 2 + [1 / 2] * 4 + [5 / 4] * 2)
    npt.assert_array_equal(_inventory(box), [2.5, 6, 2.5, 2])

    # Eight unlike cloud pairs stay cloud. Twelve cloud-rain pairs move
    # 5 units of water. Equal sizes add one small pair, six crossings at
    # equality and one rain pair when the diagonal is nonzero.
    full = _physical_drift(expanded, zero_diagonal)
    expected = (-5, -20, 5, 0) if zero_diagonal else (-11, -33, 11, 5)
    npt.assert_array_equal(full, expected)

    # Each slot omits C(w, 2) K(x,x)/V events per second. Rows give the
    # one-event changes for small cloud, threshold-forming cloud and rain.
    omitted = np.array([sum(comb(w, 2) for w in group) for group in groups])
    assert omitted.sum() == missing_pairs
    diagonal = 0.0 if zero_diagonal else _K0
    missing_rate = omitted * diagonal / _VOLUME
    missing_drift = (missing_rate * (_VOLUME / _K0)) @ np.array(
        [[0, -1, 0, 0], [-1, -2, 1, 1], [0, 0, 0, -1]]
    )
    for h in (0.25, 0.125):
        drift = _mean_change(box, h, zero_diagonal) * (_VOLUME / (_K0 * h))
        npt.assert_array_equal(full - drift, missing_drift)
        assert -(drift[1] + drift[3]) * _K0 / _VOLUME == (
            -(full[1] + full[3]) * _K0 / _VOLUME - missing_rate.sum()
        )


def test_two_drop_first_event_refinement():
    """A pair survives unchanged until merger, with constant hazard K0/V."""
    box = _box([1 / 4, 3 / 4], [1, 1])
    horizon = 2.0  # s
    exact = exp(-_K0 * horizon / _VOLUME)
    previous = 0.0
    for steps in (1, 2, 4, 8):
        h = horizon / steps
        # One rain drop signals the only possible merger. Independent
        # passes multiply survival while the two parents remain unchanged.
        rain_probability = _mean_change(box, h)[3]
        assert rain_probability == _K0 * h / _VOLUME
        survival = (1 - rain_probability) ** steps
        assert previous < survival < exact
        previous = survival


def test_rejected_step_replays_mixed_box():
    """A bound of 9/8 requires a shorter step before drawing any pairs."""
    box = _box([1 / 4, 1 / 2, 1 / 2, 5 / 4], [2, 3, 1, 2])
    initial = box.copy()
    rng = np.random.default_rng(0)
    fresh = np.random.default_rng(0)
    start = rng.bit_generator.state
    with pytest.raises(ValueError, match="probability exceeds ceiling"):
        _pass(box, 0.5, rng)
    assert rng.bit_generator.state == start
    retry = _pass(box, 0.25, rng)
    direct = _pass(initial, 0.25, fresh)
    assert retry.diagnostics.probability_bound == 9 / 16
    assert retry.diagnostics.represented_loss > 0
    npt.assert_array_equal(
        _inventory(retry.particle), _inventory(direct.particle)
    )
    assert rng.bit_generator.state == fresh.bit_generator.state != start
    for field in ("masses", "population", "charge", "volume", "density"):
        npt.assert_array_equal(getattr(box, field), getattr(initial, field))
        npt.assert_array_equal(
            getattr(retry.particle, field), getattr(direct.particle, field)
        )
