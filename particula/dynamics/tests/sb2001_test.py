"""Independent checks for the instantaneous SB2001 scalar reference."""

import math
from decimal import Decimal, localcontext
from itertools import combinations

import numpy as np
import pytest
from particula import citations
from particula.dynamics.sb2001 import (
    THRESHOLD_MASS,
    collection_kernel,
    collection_rates,
)
from particula.particles.cloud_moments import project_cloud_moments
from particula.particles.particle_data import ParticleData

_MIXED = dict(qc=8e-4, nc=1e8, qr=2e-4, nr=2e4, dry_air_density=1.25, nu=1)
_EMPTY = dict(qc=0, nc=0, qr=0, nr=0, dry_air_density=1, nu=0)
_EDGE = 2.6e-10
_BELOW = math.nextafter(_EDGE, 0)
_ABOVE = math.nextafter(_EDGE, math.inf)


@pytest.mark.parametrize(
    "x,y,expected",
    [
        (1e-10, 2e-10, 4.72e-10),  # Combined mass crosses. Both inputs cloud.
        (_BELOW, 1e-10, 7.32544e-10),
        (_EDGE, 1e-10, 2.0808e-9),
        (_ABOVE, 1e-10, 2.0808e-9),
        (_BELOW, _BELOW, 1.276288e-9),
        (_EDGE, _BELOW, 3.0056e-9),
        (_EDGE, _EDGE, 3.0056e-9),
        (_ABOVE, _EDGE, 3.0056e-9),
        (1e-9, 2e-9, 1.734e-8),
    ],
)
def test_kernel(x, y, expected):
    """Compare both orders with Eq. (4) in grams and cm³/s times 1e-6."""
    assert THRESHOLD_MASS == _EDGE
    assert collection_kernel(x, y) == collection_kernel(y, x)
    assert collection_kernel(x, y) == pytest.approx(expected, rel=1e-15, abs=0)


# Frozen using 65-digit Decimal evaluation of Appendix A in g and cm³.
# For 1 kg dry air use V = 10^6 / density cm³, L = 1000 q / V, n = N / V.
# Evaluate (A.1) directly with 1 - Lc/(Lc+Lr), then multiply the volume
# rates by V/1000 for water and V for number. No production functions.
@pytest.mark.parametrize(
    "density,water,births,swept,collected,cloud_loss,rain_loss",
    [
        (
            1.25,
            3.2553804070873674e-8,
            125.20693873412951,
            1.1445118903241705e-6,
            143063.9862905213,
            11077.58612253174,
            28.9,
        ),
        (
            0.75,
            1.9532282442524204e-8,
            75.12416324047771,
            6.867071341945023e-7,
            85838.39177431278,
            6646.551673519045,
            17.34,
        ),
    ],
)
def test_mixed(density, water, births, swept, collected, cloud_loss, rain_loss):
    """Test each signed component at fixed mass-specific inputs."""
    rates = collection_rates(**{**_MIXED, "dry_air_density": density})
    np.testing.assert_allclose(
        rates,
        [
            (-water, -2 * births, water, births),
            (-swept, -collected, swept, 0),
            (0, -cloud_loss, 0, 0),
            (0, 0, 0, -rain_loss),
        ],
        rtol=3e-15,
        atol=0,
    )
    # Closure identity from the untruncated gamma second moment
    # Zc = 1.5 n_c m², with m = 8e-12 kg. (A.9) leaves a residual.
    number_density = density * 1e8
    second = 1.5 * number_density * (8e-12) ** 2
    combined = 9.44e9 * number_density * second / density
    assert 2 * births + cloud_loss == pytest.approx(combined, rel=2e-15)
    assert rates.autoconversion.nc + rates.cloud_self_collection.nc == (
        pytest.approx(-combined, rel=2e-15)
    )


def test_rain_dominated_fit():
    """Check the complementary fraction calculation with noninteger shape."""
    rates = collection_rates(**{**_MIXED, "qr": 0.002, "nr": 2e5, "nu": 0.5})
    water = 2.370780421718128e-8
    swept = 1.1527688564795435e-5
    np.testing.assert_allclose(
        rates,
        [
            (-water, -182.3677247475483, water, 91.18386237377415),
            (-swept, -1440961.0705994295, swept, 0),
            (0, -12404.298941919118, 0, 0),
            (0, 0, 0, -2890),
        ],
        rtol=3e-15,
        atol=0,
    )


def test_empty_and_single_categories():
    """Retain conversion at zero rain and only rain number loss at zero cloud."""
    np.testing.assert_array_equal(collection_rates(**_EMPTY), np.zeros((4, 4)))
    cloud = collection_rates(**{**_EMPTY, "qc": 1e-3, "nc": 1e8})
    water = 1.4523076923076922e-9
    np.testing.assert_allclose(
        cloud,
        [
            (-water, -11.171597633136095, water, 5.585798816568047),
            (0, 0, 0, 0),
            (0, -18868.828402366864, 0, 0),
            (0, 0, 0, 0),
        ],
        rtol=2e-15,
        atol=0,
    )
    rain = collection_rates(
        **{**_EMPTY, "qr": 2e-4, "nr": 2e4, "dry_air_density": 0.75}
    )
    expected = np.zeros((4, 4))
    expected[3, 3] = -17.34
    np.testing.assert_allclose(rain, expected, rtol=2e-15, atol=0)


def test_nearly_empty_categories():
    """Keep nonzero terms even when adding the minority water rounds away."""
    cloud_trace = collection_rates(
        qc=1e-24, nc=1e-13, qr=1e-3, nr=1e5, dry_air_density=1, nu=3
    )
    rain_trace = collection_rates(
        qc=1e-3, nc=1e8, qr=1e-24, nr=1e-15, dry_air_density=1, nu=0
    )
    for rates, expected in (
        (
            cloud_trace,
            [
                3.971153846153846e-52,
                5.768454435562634e-27,
                -1.179694526627219e-38,
                -578,
            ],
        ),
        (
            rain_trace,
            [1.4523076923122655e-9, 9.248e-98, -18868.828402366828, -5.78e-39],
        ),
    ):
        np.testing.assert_allclose(
            [
                rates.autoconversion.qr,
                rates.accretion.qr,
                rates.cloud_self_collection.nc,
                rates.rain_self_collection.nr,
            ],
            expected,
            rtol=4e-15,
            atol=0,
        )


@pytest.mark.parametrize("nu", [0, 0.5, 1, 2, 3])
@pytest.mark.parametrize("qr", [0, 1e-12, 5e-7, 0.001, 0.0011, 0.1])
def test_budgets(nu, qr):
    """Check separate transfers and number losses across the fit."""
    rates = collection_rates(
        qc=0.001, nc=1e8, qr=qr, nr=qr / 1e-8, dry_air_density=1, nu=nu
    )
    for term in rates:
        assert term.qr == -term.qc >= 0
        assert term.nc + term.nr <= 0
    assert rates.autoconversion.nc == -2 * rates.autoconversion.nr
    assert rates.accretion.nr == 0
    assert rates.cloud_self_collection.qr == rates.rain_self_collection.qr == 0
    assert sum(t.nc + t.nr for t in rates) < 0


def test_moment_cutoff():
    """Test the rounded threshold product with an exact power-of-two scale."""
    number = 2**20
    for mass in (_BELOW, _EDGE, _ABOVE):
        cloud = {**_EMPTY, "qc": mass * number, "nc": number}
        rain = {**_EMPTY, "qr": mass * number, "nr": number}
        assert collection_rates(**rain).rain_self_collection.nr < 0
        if mass < _EDGE:
            assert collection_rates(**cloud).autoconversion.nr > 0
        else:
            with pytest.raises(ValueError, match="Cloud mean"):
                collection_rates(**cloud)


@pytest.mark.parametrize(
    "changes",
    [
        {"nc": 0},
        {"qc": 0},
        {"nr": 0},
        {"qr": 0},
        {"nu": -0.1},
        {"nu": 3.01},
        {"dry_air_density": 0},
        {"dry_air_density": -1},
        {"qr": -1e-10},
        {"nc": np.inf},
        {"nr": np.nan},
        {"nc": 2**53 + 1},
        {"nc": 2**80},
        {"nu": True},
        {"qc": np.array(8e-4)},
        {"qr": 1j},
    ],
)
def test_reject_invalid(changes):
    """Reject invalid states with and without capture."""
    with pytest.raises(ValueError):
        collection_rates(**{**_MIXED, **changes})
    with citations.collect() as run, pytest.raises(ValueError):
        collection_rates(**{**_MIXED, **changes})
    assert not run.cite().snapshots()


def test_reject_unphysical_split_and_range_errors():
    """No positive (A.9) residual, clipping, nonfinite rates or false credit."""
    with citations.collect() as run:
        with pytest.raises(ValueError, match="exceeds"):
            collection_rates(**{**_MIXED, "nc": 8e6, "nu": 0})
        for bad in (0, -1, math.inf, math.nan, True):
            with pytest.raises(ValueError):
                collection_kernel(bad, 1e-10)
        with pytest.raises(FloatingPointError):
            collection_kernel(1e308, 1e308)
        with pytest.raises(FloatingPointError):
            collection_rates(**{**_MIXED, "dry_air_density": 1e308})
        collection_rates(**_EMPTY)
    assert not run.cite().snapshots()


@pytest.mark.parametrize(
    "inputs,branches",
    [
        (_MIXED, ["accretion", "cloud", "rain"]),
        ({**_MIXED, "qr": 0, "nr": 0}, ["cloud"]),
        ({**_MIXED, "qc": 0, "nc": 0}, ["rain"]),
    ],
)
def test_citation_selection(inputs, branches):
    """Credit only the contributing methods, separately from the pair law."""
    expected = collection_rates(**inputs)
    with citations.collect() as run:
        assert collection_rates(**inputs) == expected
    report = run.cite()
    assert report.snapshots()[0].data()["observed"] == [
        "coagulation.sb2001." + suffix for suffix in branches
    ]
    assert "10.1016/S0169-8095(01)00126-0" in str(
        report.explain("Seifert2001Collection")
    )
    with citations.collect() as pair:
        collection_kernel(np.float64(1e-10), 2e-10)
    assert pair.cite().snapshots()[0].data()["observed"] == [
        "coagulation.sb2001.kernel"
    ]


def test_direct_cloud_pair_accounting():
    """Count physical mergers independently of the Appendix A closure."""
    # In 1 m³ each distinct pair has rate K / 1 m³. The two small
    # droplets stay cloud together. Either small plus large becomes rain.
    small, large = 2**-34, 2**-32
    masses = (small, small, large)
    assert max(masses) < _EDGE
    changes = []
    for a, b in combinations(masses, 2):
        product = a + b
        cloud_loss = 2 - int(product < _EDGE)
        rain_gain = int(product >= _EDGE)
        changes.append((collection_kernel(a, b), cloud_loss, rain_gain))

    assert [(c, r) for _, c, r in changes] == [(1, 0), (2, 1), (2, 1)]
    same = 9.44e9 * 2 * small**2
    mixed = 9.44e9 * (small**2 + large**2)
    mergers, crossings = same + 2 * mixed, 2 * mixed
    cloud = math.fsum(k * c for k, c, _ in changes)
    rain = math.fsum(k * r for k, _, r in changes)
    assert cloud == pytest.approx(mergers + crossings, rel=1e-15, abs=0)
    assert rain == pytest.approx(crossings, rel=1e-15, abs=0)
    assert cloud - rain == pytest.approx(mergers, rel=1e-15, abs=0)
    # Merely substituting C = E and J = H into the modeled residual
    # would miss H cloud losses. No bulk fit is assumed for these drops.
    assert cloud - mergers == pytest.approx(crossings, rel=1e-15, abs=0)


@pytest.mark.parametrize("seconds", [1.0, 0.1, 0.3, 3.7, 9.1])
def test_first_rain_increment(seconds):
    """Two separately rounded moments can represent threshold drops."""
    state = dict(qc=0.0006, nc=1e8, dry_air_density=1.25, nu=1)
    conversion = collection_rates(**state, qr=0, nr=0).autoconversion
    water = seconds * conversion.qr
    number = seconds * conversion.nr
    if seconds == 1:
        assert water == math.nextafter(_EDGE * number, 0)
    rates = collection_rates(**state, qr=water, nr=number)
    assert rates.rain_self_collection.nr < 0
    assert rates.accretion.qr > 0


@pytest.mark.parametrize("count,dry_mass", [(1, 1.1), (7, 1.0)])
def test_projected_threshold_drops(count, dry_mass):
    """Admit the native projection of exact rain drops without adjustment."""
    particles = ParticleData(
        masses=np.full((1, count, 1), _EDGE),
        population=np.ones((1, count)),
        charge=np.zeros((1, count)),
        density=np.array([1000.0]),
        volume=np.ones(1),
        distribution_type="particle_resolved",
    )
    fields = project_cloud_moments(
        particles,
        water_index=0,
        materials=(("water", 1000.0),),
        dry_air_mass=np.array([dry_mass]),
        liquid_mass_cutoff=_EDGE,
    ).values
    assert fields["mass", "cloud"][0] == fields["number", "cloud"][0] == 0
    water, number = fields["mass", "rain"][0], fields["number", "rain"][0]
    assert number == count / dry_mass
    assert math.nextafter(_EDGE * number, 0) <= water <= _EDGE * number
    rates = collection_rates(
        qc=0, nc=0, qr=water, nr=number, dry_air_density=dry_mass, nu=1
    )
    assert rates.rain_self_collection.nr == -5.78 * dry_mass * water * number


@pytest.mark.parametrize(
    "count,weight,interleave",
    [(126, 1.0, False), (200, 1.0, True), (2000, 1.0, True), (200, 0.1, True)],
)
def test_projected_rain_after_masked_sums(count, weight, interleave):
    """Feed native threshold projections into the unchanged scalar bound."""
    masses = np.tile([_EDGE, _EDGE / 4] if interleave else [_EDGE], count)
    with localcontext() as context:
        context.prec = 120
        total = Decimal(weight) * count
        expected = [
            float(total * Decimal(_EDGE) / Decimal(1.1)),
            float(total / Decimal(1.1)),
        ]
    for order in (np.arange(masses.size), np.argsort(masses)):
        water = masses[order][None, :]
        rain = water >= _EDGE
        population = np.full_like(water, weight)
        fields = project_cloud_moments(
            ParticleData(
                masses=water[:, :, None],
                population=population,
                charge=np.zeros_like(water),
                density=np.array([1000.0]),
                volume=np.ones(1),
                distribution_type="particle_resolved",
            ),
            water_index=0,
            materials=(("water", 1000.0),),
            dry_air_mass=np.array([1.1]),
            liquid_mass_cutoff=_EDGE,
        ).values
        qr, nr = fields["mass", "rain"][0], fields["number", "rain"][0]
        # Reduction order varies. A deficit requires one final rounding
        # for both totals. Otherwise allow the original n-term sum error.
        raw_q = np.sum(population * water, axis=1, where=rain)[0] / 1.1
        raw_n = np.sum(population, axis=1, where=rain)[0] / 1.1
        if raw_q < _EDGE * raw_n:
            np.testing.assert_array_equal([qr, nr], expected)
        else:
            np.testing.assert_allclose(
                [qr, nr], expected, rtol=count * np.finfo(float).eps, atol=0
            )
        rates = collection_rates(
            qc=fields["mass", "cloud"][0],
            nc=fields["number", "cloud"][0],
            qr=qr,
            nr=nr,
            dry_air_density=1.1,
            nu=3,
        )
        assert rates.rain_self_collection.nr < 0


@pytest.mark.parametrize("number", [0.75, 7.0, 1 / _EDGE, 1.1e-135, 1.1e140])
def test_rain_rounding_window(number):
    """Count neighbors across a power of two and at extreme scales."""
    boundary = _EDGE * number
    state = {**_EMPTY, "nr": number}
    water = math.nextafter(boundary, math.inf)
    for _ in range(6):  # above, equal, then predecessors one through four
        result = collection_rates(**{**state, "qr": water})
        assert result.rain_self_collection.nr == -5.78 * water * number
        water = math.nextafter(water, 0)
    for invalid in (water, boundary * 0.99):
        with pytest.raises(ValueError, match="Rain mean"):
            collection_rates(**{**state, "qr": invalid})


@pytest.mark.parametrize("number", [1e-310, 1e-170, 1e170])
def test_rain_arithmetic_range(number):
    """Preserve underflow and overflow failures even at the boundary."""
    with pytest.raises(FloatingPointError):
        collection_rates(**{**_EMPTY, "nr": number, "qr": _EDGE * number})
