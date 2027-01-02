"""Independent initial inventories and rate budgets for the four small boxes."""

import math
from fractions import Fraction
from itertools import combinations_with_replacement

import numpy as np
import pytest
from numpy.testing import assert_allclose
from particula.dynamics import sb2001
from particula.dynamics.coagulation.particle_resolved_step._cloud_pair_reference import (
    cloud_pair_tendencies,
)
from particula.particles.cloud_moments import project_cloud_moments
from scripts.bulk_cloud import comparison_inputs as boxes

_CASES = ("A", "B", "C", "rainy")
_XT = 2.6e-10
_MEAN = 2.0**-35
_VOLUME = 2.0**-19
_MD = _VOLUME * 1.125


@pytest.fixture(scope="module")
def rates():
    """Run the quadratic physical enumeration only once per case."""
    return {name: boxes.initial_rates(name) for name in _CASES}


def _moments(projection):
    return np.array(
        [
            projection.values[kind, category][0]
            for category in ("cloud", "rain")
            for kind in ("mass", "number")
        ]
    )


def test_matched_inputs_and_initial_contrast(rates):
    """Require exact equality within each closure, including process splits."""
    a, b = rates["A"], rates["B"]
    for name, sizes, counts in (
        ("A", [31, 33], 64),
        ("B", [24, 280], [124, 4]),
    ):
        np.testing.assert_array_equal(
            boxes.sample(name).masses.ravel(),
            np.repeat(sizes, counts) * 2.0**-40,
        )
    assert boxes.CUTOFF == _XT and boxes.NU == 0
    assert boxes.TEMPERATURE == 285 and boxes.PRESSURE == pytest.approx(
        92037.97, abs=0.01
    )
    np.testing.assert_array_equal(
        _moments(a.projection), _moments(b.projection)
    )
    assert a.bulk == b.bulk
    assert a.kessler == b.kessler
    for left, right in ((a.distinct, b.distinct), (a.mean_field, b.mean_field)):
        assert left.rain_number == left.rain_liquid == 0
        assert right.rain_number > 0 and right.rain_liquid > 0


@pytest.mark.parametrize("case", _CASES)
def test_inventory_and_replication(case, rates):
    """Check dry normalization, loading, radii and the scaled discrete bins."""
    drops = boxes.sample(case)
    rain = 2 if case == "rainy" else 0
    assert drops.distribution_type == "particle_resolved"
    assert drops.density.tolist() == [1000.0]
    assert drops.volume.tolist() == [_VOLUME]
    np.testing.assert_array_equal(drops.population, np.ones((1, 128 + rain)))
    masses = drops.masses.ravel()
    cloud = masses[masses < _XT]
    assert 0.1 <= masses.sum() * 1000 / _VOLUME <= 3
    for x in (cloud, cloud.mean()):
        assert 8 <= np.cbrt(3 * x / (4 * math.pi * 1000)).mean() * 1e6 <= 20

    a = _XT / _MEAN
    mean = _MEAN * (1 - a / math.expm1(a)) if case == "C" else _MEAN
    expected = np.array([128 * mean, 128, rain * 2 * _XT, rain]) / _MD
    base = rates[case].projection
    assert base.dry_air_mass.tolist() == [_MD] and not base.dry_mass
    assert_allclose(_moments(base), expected, rtol=2e-15, atol=0)

    copies = 1_000_003
    scaled = boxes.sample(case, copies=copies)
    assert scaled.distribution_type == "discrete"
    assert scaled.volume.tolist() == [_VOLUME * copies]
    unique, counts = np.unique(masses, return_counts=True)
    np.testing.assert_array_equal(scaled.masses.ravel(), unique)
    np.testing.assert_array_equal(scaled.population.ravel(), copies * counts)
    projection = project_cloud_moments(
        scaled,
        materials=boxes.MATERIALS,
        water_index=0,
        dry_air_mass=scaled.volume * boxes.DRY_DENSITY,
        liquid_mass_cutoff=_XT,
    )
    assert_allclose(_moments(projection), expected, rtol=2e-15, atol=0)


def test_gamma_cell_means():
    """Integrate each conditional mean by independent Gaussian quadrature."""
    masses = boxes.sample("C").masses.ravel()
    edges = -np.log1p(np.arange(129) * (math.expm1(-_XT / _MEAN) / 128))
    edges[-1] = _XT / _MEAN  # Avoid inverting the nearly unit final CDF.
    nodes, weights = np.polynomial.legendre.leggauss(16)
    y = edges[:-1, None] + np.diff(edges)[:, None] * (nodes + 1) / 2
    density = np.exp(-y)
    expected = ((y * density) @ weights) / (density @ weights)
    assert_allclose(masses / _MEAN, expected, rtol=0, atol=8e-15)
    assert_allclose(
        np.mean((masses / _MEAN) ** 2), 1.98094336282302, rtol=2e-15, atol=0
    )


@pytest.mark.parametrize(
    "case, tail, crossings, headroom, gap",
    [
        ("A", 0, 0, 2.29e-10, 1.99e-10),
        ("B", 4, 124 * 4 + 6, 5.34e-12, 1.64e-11),
        ("C", 1, 4, 9.21e-11, 6.28e-13),
        ("rainy", 0, 0, 2.29e-10, 1.99e-10),
    ],
)
def test_binary_cutoff_margins(case, tail, crossings, headroom, gap):
    """Include the diagonal in the rounding check only."""
    masses = boxes.sample(case).masses.ravel()
    cloud = masses[masses < _XT].tolist()
    assert _XT - max(cloud) > headroom
    assert sum(x > _XT / 2 for x in cloud) == tail
    cutoff = Fraction(_XT)
    count = 0
    for i, j in combinations_with_replacement(range(len(cloud)), 2):
        x, y = cloud[i], cloud[j]
        delta = Fraction(x) + Fraction(y) - cutoff
        assert abs(delta) > gap
        assert (x + y >= _XT) == (delta >= 0)
        count += i != j and delta >= 0
    assert count == crossings


def test_rounded_promotion():
    """An exact subthreshold pair can round to an individual rain drop."""
    drops = boxes.sample("A")
    x = 2.0**-34
    y = _XT - x
    below = math.nextafter(x, 0)
    assert Fraction(x) + Fraction(y) == Fraction(_XT)
    assert Fraction(below) + Fraction(y) < Fraction(_XT)
    assert below + y == x + y == _XT
    drops.masses.fill(0)
    drops.population.fill(0)
    drops.population[0, :2] = 1
    for first in (below, x):
        drops.masses[0, :2, 0] = [first, y]
        pair = cloud_pair_tendencies(
            drops,
            materials=boxes.MATERIALS,
            dry_air_mass=np.array([_MD]),
            liquid_mass_cutoff=_XT,
            kernel=sb2001.collection_kernel,
        )
        assert (pair.rain_number > 0) == (first == x)
    drops.masses[0, :2, 0] = [below + y, 0]
    drops.population[0, 1] = 0
    projected = project_cloud_moments(
        drops,
        materials=boxes.MATERIALS,
        water_index=0,
        dry_air_mass=np.array([_MD]),
        liquid_mass_cutoff=_XT,
    )
    np.testing.assert_array_equal(
        _moments(projected), [0, 0, _XT / _MD, 1 / _MD]
    )


@pytest.mark.parametrize("case", _CASES)
def test_pair_budgets(case, rates):
    """Sum ordered mass-bin pairs at half weight, with or without replacement."""
    masses, weights = np.unique(boxes.sample(case).masses, return_counts=True)
    x, y = masses[:, None], masses[None, :]
    cloud = (x < _XT) & (y < _XT)
    kernel = np.where(cloud, 9.44e9 * (x**2 + y**2), 5.78 * (x + y))
    cross = cloud & (x + y >= _XT)  # Exact classification checked above.
    mixed = (x < _XT) ^ (y < _XT)
    rain = (x >= _XT) & (y >= _XT)
    ordered = np.outer(weights, weights)
    result = rates[case]
    for counts, actual in (
        (ordered - np.diag(weights), result.distinct),
        (ordered, result.mean_field),
    ):
        events = counts * kernel / (2 * _VOLUME * _MD)
        water = np.sum(events[cross] * (x + y)[cross]) + np.sum(
            events[mixed] * np.minimum(x, y)[mixed]
        )
        loss = events[cloud].sum() + events[cross].sum() + events[mixed].sum()
        gain = events[cross].sum() - events[rain].sum()
        assert_allclose(
            actual, [-water, -loss, water, gain], rtol=2e-15, atol=0
        )
        assert actual.cloud_liquid + actual.rain_liquid == 0
        assert_allclose(
            actual.cloud_number + actual.rain_number,
            -events.sum(),
            rtol=2e-15,
            atol=0,
        )


@pytest.mark.parametrize("case", _CASES)
def test_bulk_budgets(case, rates):
    """Evaluate the audited Appendix A terms at nu=0 and the WRF limit."""
    result = rates[case]
    qc, nc, qr, nr = _moments(result.projection)
    mean = qc / nc
    tau = qr / (qc + qr)
    z = tau**0.68
    factor = 1 + 600 * z * (1 - z) ** 3 / (1 - tau) ** 2
    conversion = 1.125 * 9.44e9 * qc**2 * mean**2 * 8 * factor / (20 * _XT)
    accretion = 1.125 * 5.78 * qc * qr * (tau / (tau + 0.0005)) ** 4
    births = conversion / _XT
    sink = 2 * 1.125 * 9.44e9 * qc**2
    expected = [
        [-conversion, -2 * births, conversion, births],
        [-accretion, -accretion / mean, accretion, 0],
        [0, 2 * births - sink, 0, 0],
        [0, 0, 0, -1.125 * 5.78 * nr * qr],
    ]
    assert_allclose(result.bulk, expected, rtol=3e-15, atol=0)
    for term in result.bulk:
        assert term.qc + term.qr == 0 and term.nc + term.nr <= 0
    assert_allclose(
        result.kessler,
        [max(qc - 0.001, 0) / 1000, 2.2 * qc * qr**0.875],
        rtol=2e-15,
        atol=0,
    )


def test_last_exact_count():
    """The largest admitted total still preserves the four-drop tail ratio."""
    copies = 2**53 // 128
    scaled = boxes.sample("B", copies=copies)
    np.testing.assert_array_equal(
        scaled.population, [[124 * copies, 4 * copies]]
    )
    assert scaled.population.sum() == 2**53


@pytest.mark.parametrize("copies", [False, 0, -1, 1.5, 2**53 // 130 + 1])
def test_invalid_scale(copies):
    """Reject ambiguous counts and overflow before expanding any population."""
    with pytest.raises(ValueError, match="integer copies"):
        boxes.sample("rainy", copies=copies)


def test_unknown_case():
    """Never silently substitute another spectrum."""
    with pytest.raises(ValueError, match="Expected A"):
        boxes.initial_rates("unknown")
