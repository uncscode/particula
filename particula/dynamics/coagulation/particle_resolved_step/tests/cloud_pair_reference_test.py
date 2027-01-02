"""Compare direct rates with frozen inventories and one-merger projections.

All manufactured masses, volumes and rates in the exact comparisons are
binary fractions. These examples test counting and units only.
"""

from itertools import combinations, permutations

import numpy as np
import numpy.testing as npt
import pytest
from particula.dynamics.coagulation.particle_resolved_step._cloud_pair_reference import (
    cloud_pair_tendencies,
)
from particula.particles.cloud_moments import project_cloud_moments
from particula.particles.particle_data import ParticleData

_CUTOFF = 2.0**-40  # kg per drop
_VOLUME = 0.25  # m³
_MD = 2.0  # kg dry air
_K0 = 2.0**-20  # m³/s
_WATER = (("water", 1000.0),)


def _drops(fractions, volume=_VOLUME):
    """Use zero for a free slot, never a massless physical drop."""
    masses = np.asarray(fractions, dtype=np.float64).reshape(1, -1)
    return ParticleData(
        masses=masses[:, :, None] * _CUTOFF,
        population=(masses > 0).astype(np.float64),
        charge=np.zeros_like(masses),
        density=np.array([1000.0]),
        volume=np.array([volume]),
        distribution_type="particle_resolved",
    )


def _constant(left, right):
    return _K0


def _rates(drops, **overrides):
    options = dict(
        materials=_WATER,
        dry_air_mass=np.array([_MD]),
        liquid_mass_cutoff=_CUTOFF,
        kernel=_constant,
    )
    options.update(overrides)
    return cloud_pair_tendencies(drops, **options)


def _inventory(fractions):
    """Project S = (Md qc/xt, Md Nc, Md qr/xt, Md Nr)."""
    fields = project_cloud_moments(
        _drops(fractions),
        water_index=0,
        materials=_WATER,
        dry_air_mass=np.array([_MD]),
        liquid_mass_cutoff=_CUTOFF,
    ).values
    return _MD * np.array(
        [
            fields["mass", "cloud"][0] / _CUTOFF,
            fields["number", "cloud"][0],
            fields["mass", "rain"][0] / _CUTOFF,
            fields["number", "rain"][0],
        ]
    )


@pytest.mark.parametrize(
    "sample, crossings, expected",
    [
        ([3 / 8] * 8, 0, (0, -28, 0, 0)),
        ([5 / 16] * 7 + [13 / 16], 7, (-63 / 8, -35, 63 / 8, 7)),
    ],
)
def test_equal_moments_different_rain_formation(sample, crossings, expected):
    """Twenty-one small B pairs stay cloud. Seven transfer 9/8 each."""
    initial = _inventory(sample)
    npt.assert_array_equal(initial, [3, 8, 0, 0])
    # Start afresh for each alternative. Project the entire remaining box
    # independently of the direct category bookkeeping.
    changes = []
    for i, j in combinations(range(8), 2):
        after = sample.copy()
        after[i] += after.pop(j)
        changes.append(_inventory(after) - initial)
    assert len(changes) == 28
    assert sum(delta[3] == 1 for delta in changes) == crossings
    npt.assert_array_equal(np.sum(changes, axis=0), expected)

    scale = _MD * _VOLUME / _K0
    actual = np.array(_rates(_drops(sample))) * scale
    actual[[0, 2]] /= _CUTOFF
    npt.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "sample, expected",
    [
        ([1 / 4, 1 / 4], (0, -1, 0, 0)),
        ([1 / 4, 3 / 4], (-1, -2, 1, 1)),
        ([3 / 4, 3 / 4], (-1.5, -2, 1.5, 1)),
        ([1, 1 / 4], (-0.25, -1, 0.25, 0)),
        ([1, 2], (0, 0, 0, -1)),
    ],
)
def test_single_pair(sample, expected):
    """A single event has a known extensive change in threshold units."""
    npt.assert_array_equal(
        _inventory([sum(sample)]) - _inventory(sample), expected
    )
    scale = np.array([_CUTOFF, 1, _CUTOFF, 1]) * _K0 / (_MD * _VOLUME)
    npt.assert_array_equal(_rates(_drops(sample)), scale * expected)


def test_exact_sum_just_below_cutoff():
    """A sum rounding up to the cutoff in binary64 is still below it."""
    below_half = np.nextafter(0.5, 0.0)
    assert below_half + 0.5 == 1
    rates = _rates(_drops([below_half, 0.5]))
    assert rates == (0, -_K0 / (_MD * _VOLUME), 0, 0)


def test_small_transfer_into_large_rain_drop():
    """Whole-box subtraction would erase this cloud contribution."""
    small = 2.0**-55
    assert 1 + small == 1
    factor = _K0 / (_MD * _VOLUME)
    water = small * _CUTOFF * factor
    assert _rates(_drops([small, 1])) == (-water, -factor, water, 0)


@pytest.mark.parametrize("volume, md", [(0.25, 2.0), (4.0, 2.0), (0.25, 0.5)])
def test_nonuniform_kernel_and_permutations(volume, md):
    """Check SI scaling and all permutations including an empty slot."""

    def kernel(left, right):
        return _K0 * (left + right) / _CUTOFF

    # (1/4, 3/4) crosses at K0. The two cloud-rain events at 5/4
    # and 7/4 K0 add 5/16 and 21/16 to the transferred mass.
    factor = _K0 / (volume * md)
    water = (1 + 5 / 16 + 21 / 16) * _CUTOFF * factor
    for sample in permutations([0, 1 / 4, 3 / 4, 1]):
        drops = _drops(sample, volume)
        dry = np.array([md])
        for field in (
            drops.masses,
            drops.population,
            drops.charge,
            drops.density,
            drops.volume,
            dry,
        ):
            field.flags.writeable = False
        rates = _rates(drops, dry_air_mass=dry, kernel=kernel)
        assert rates == (-water, -5 * factor, water, factor)
        assert rates.cloud_liquid + rates.rain_liquid == 0
        assert rates.cloud_number + rates.rain_number == -4 * factor


@pytest.mark.parametrize("sample", [[], [0, 0], [0, 0.5], [1]])
def test_no_pairs(sample):
    """Do not evaluate the kernel on a self-pair or an empty slot."""

    def unexpected(left, right):
        pytest.fail("no physical pair")

    assert _rates(_drops(sample), kernel=unexpected) == (0, 0, 0, 0)


def test_zero_kernel():
    """Zero is admissible even for a pair at the threshold."""
    assert _rates(_drops([0.5, 0.5]), kernel=lambda x, y: 0.0) == (0, 0, 0, 0)


@pytest.mark.parametrize("count", [0, 0.5, 2, np.nextafter(1.0, 2.0), np.nan])
def test_invalid_occupancy(count):
    """Reject malformed or weighted slots before any callback."""
    drops = _drops([0.25, 0.5, 0.75])
    drops.population[0, 2] = count
    with pytest.raises(ValueError):
        _rates(drops, kernel=lambda x, y: pytest.fail("invalid sample"))


@pytest.mark.parametrize(
    "attribute, value",
    [
        ("distribution_type", "discrete"),
        ("masses", np.array([[[0.0], [1.0]]])),
        ("population", np.ma.array([[1.0, 1.0]], mask=[[0, 1]])),
        ("volume", np.array([0.0])),
        ("volume", np.array([np.inf])),
    ],
)
def test_invalid_sample(attribute, value):
    """Keep the resolved representation and projection admission checks."""
    drops = _drops([0.25, 0.5])
    setattr(drops, attribute, value)
    with pytest.raises(ValueError):
        _rates(drops)


def test_extra_material_lane():
    """Even an unoccupied second material is outside this reference."""
    drops = _drops([0.25, 0.5])
    drops.masses = np.array([[[0.25, 0.0], [0.5, 0.0]]]) * _CUTOFF
    drops.density = np.array([1000.0, 2000.0])
    with pytest.raises(ValueError, match="only water"):
        _rates(drops, materials=(*_WATER, ("salt", 2000.0)))


def test_multiple_boxes():
    """Separate boxes must never supply a pair to each other."""
    drops = _drops([0.5])
    drops.masses = drops.masses.repeat(2, axis=0)
    drops.population = drops.population.repeat(2, axis=0)
    drops.charge = drops.charge.repeat(2, axis=0)
    drops.volume = drops.volume.repeat(2)
    with pytest.raises(ValueError, match="one resolved box"):
        _rates(drops, dry_air_mass=np.ones(2))


@pytest.mark.parametrize(
    "overrides",
    [
        {"materials": (("salt", 1000.0),)},
        {"liquid_mass_cutoff": 0.0},
        {"liquid_mass_cutoff": np.nan},
        {"dry_air_mass": np.array([-1.0])},
        {"dry_air_mass": np.array([np.inf])},
    ],
)
def test_invalid_metadata(overrides):
    """Validate the box and threshold even when empty."""
    with pytest.raises(ValueError):
        _rates(_drops([]), **overrides)


@pytest.mark.parametrize("bad", [-1.0, np.inf, np.nan, True, np.array([1.0])])
def test_invalid_kernel_value(bad):
    """Check the reverse evaluation independently."""
    with pytest.raises(ValueError, match="finite nonnegative"):
        _rates(_drops([0.25, 0.75]), kernel=lambda x, y: _K0 if x < y else bad)


def test_asymmetric_kernel():
    """A late failure leaves the original sample intact."""
    drops = _drops([0.25, 0.25, 0.5])
    before = drops.copy()
    with pytest.raises(ValueError, match="symmetric"):
        _rates(drops, kernel=lambda x, y: x / _CUTOFF * _K0)
    npt.assert_array_equal(drops.masses, before.masses)
    npt.assert_array_equal(drops.population, before.population)


def test_noncallable_kernel():
    """Require a kernel even for an empty box."""
    with pytest.raises(TypeError, match="callable"):
        _rates(_drops([]), kernel=None)


@pytest.mark.parametrize("value", [np.finfo(float).max, 2.0**-1074])
def test_unrepresentable_tendency(value):
    """Reject overflowing number loss or vanishing nonzero mass flux."""
    with pytest.raises(ValueError, match="tendency"):
        _rates(_drops([0.5, 0.5]), kernel=lambda x, y: value)
