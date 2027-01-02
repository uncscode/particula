"""Independent checks for the instantaneous SB2001 scalar reference."""

import math

import numpy as np
import pytest
from particula import citations
from particula.dynamics.sb2001 import (
    THRESHOLD_MASS,
    collection_kernel,
    collection_rates,
)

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
    # Independent count budget from the integrated gamma second moment
    # Zc = 1.5 n_c m², with m = 8e-12 kg. Account for two losses per
    # crossing and one per non-crossing pair.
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
        if mass < _EDGE:
            assert collection_rates(**cloud).autoconversion.nr > 0
            with pytest.raises(ValueError, match="Rain mean"):
                collection_rates(**rain)
        else:
            assert collection_rates(**rain).rain_self_collection.nr < 0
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
    """No negative event counts, clipping, nonfinite results or false credit."""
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
